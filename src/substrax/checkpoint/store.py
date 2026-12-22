"""The checkpoint store protocol and its Orbax V1 implementation.

A checkpoint is a step holding named items (``model``, ``optimizer``, ``rng``,
``data_iterator``, ``extensions``), each written as a native Orbax V1 checkpointable, beside
one :class:`~substrax.checkpoint.metadata.CheckpointMetadata` JSON record and one ``dtypes``
JSON record written with :class:`orbax.checkpoint.v1.handlers.JsonHandler`. Native PyTree
checkpointables carry arrays, typed PRNG keys, and plain-Python leaves (ints, floats, strings,
booleans, lists) alike, so restoring a checkpoint never executes code.

Restoring onto templates places every array on its template leaf's device, whatever topology
the checkpoint was written on; without templates the items come back as stored. A template
whose dtype differs from a saved array's is refused before any array is read, unless the caller
asks for the cast with ``cast_dtypes=True``: Orbax would otherwise cast every array to its
template's dtype. ``save`` and ``save_async`` write every array's dtype as a ``dtypes`` JSON
item beside the metadata record, so the comparison reads one small file; a checkpoint written
without it is compared against Orbax V1's per-item metadata. An item restored without a
template is compared after it is read, which catches a 64-bit array jax creates at 32 bits
while its x64 mode is off.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import threading
from collections.abc import Generator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable, Self

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import DTypeLike
from orbax.checkpoint import v1 as ocp
from pydantic import TypeAdapter

from substrax.checkpoint.errors import (
    CheckpointDtypeMismatchError,
    CheckpointNotFoundError,
    CheckpointNotWrittenError,
    DtypeMismatch,
)
from substrax.checkpoint.metadata import (
    check_extra,
    check_item_names,
    CheckpointMetadata,
    library_versions,
    now_iso,
    Producer,
)
from substrax.typing import JsonValue, PyTree


logger = logging.getLogger(__name__)

METADATA_ITEM = "metadata"
# Every array's dtype by item and leaf path, a JSON checkpointable beside the metadata record
# so the record that best_step reads for every step stays small.
DTYPES_ITEM = "dtypes"
_JSON_HANDLER_FILENAME = "data.json"
# The two JSON checkpointables as Orbax V1's JsonHandler returns them, checked before use.
_JSON_OBJECT: TypeAdapter[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue])
_RECORDED_DTYPES: TypeAdapter[dict[str, dict[str, str]]] = TypeAdapter(dict[str, dict[str, str]])

BestMode = Literal["min", "max"]


@dataclass(frozen=True, slots=True, kw_only=True)
class Checkpoint:
    """A restored checkpoint: its step, its items by name and its metadata."""

    step: int
    items: dict[str, PyTree]
    metadata: CheckpointMetadata


@runtime_checkable
class CheckpointStore(Protocol):
    """Step-addressed checkpoint store contract.

    Implementations persist named items plus a metadata record under an integer step
    and restore them back. Training code depends on this protocol; the Orbax class is
    the one implementation.
    """

    def save(
        self,
        step: int,
        items: Mapping[str, PyTree],
        *,
        epoch: int | None = None,
        metrics: Mapping[str, float] | None = None,
        producer: Producer | None = None,
        extra: Mapping[str, JsonValue] | None = None,
        overwrite: bool = False,
    ) -> Path:
        """Write ``items`` at ``step``, wait for completion, and return its directory."""
        ...

    def save_async(
        self,
        step: int,
        items: Mapping[str, PyTree],
        *,
        epoch: int | None = None,
        metrics: Mapping[str, float] | None = None,
        producer: Producer | None = None,
        extra: Mapping[str, JsonValue] | None = None,
        overwrite: bool = False,
    ) -> Path:
        """Capture ``items`` at ``step`` and persist asynchronously in the background."""
        ...

    def wait_until_finished(self) -> None:  # noqa: DOC503  # re-raises pending write errors
        """Wait for any pending asynchronous save and propagate background errors."""
        ...

    def restore(
        self,
        step: int,
        *,
        templates: Mapping[str, PyTree] | None = None,
        cast_dtypes: bool = False,
    ) -> Checkpoint:
        """Read the checkpoint at ``step``, onto ``templates`` where given."""
        ...

    def read_metadata(self, step: int) -> CheckpointMetadata:
        """Read only the metadata record of ``step``."""
        ...

    def list_steps(self) -> list[int]:
        """Every step held, ascending."""
        ...

    def latest_step(self) -> int | None:
        """The newest step, or ``None`` for an empty store."""
        ...

    def best_step(self, metric: str, *, mode: BestMode = "min") -> int | None:
        """The step whose ``metric`` is the lowest or highest, or ``None`` when none has it."""
        ...

    def delete(self, step: int) -> None:
        """Remove the checkpoint at ``step``."""
        ...

    def close(self) -> None:  # noqa: DOC503  # re-raises pending write errors
        """Release backend resources."""
        ...


# Orbax stores a typed PRNG key by its data, which is uint32 for every jax key implementation.
_KEY_DATA_DTYPE = "uint32"


def _dtype_name(dtype: DTypeLike) -> str:
    """The name a dtype is recorded and compared by; a typed PRNG key by its data's dtype."""
    if jnp.issubdtype(dtype, jax.dtypes.prng_key):
        return _KEY_DATA_DTYPE
    return str(np.dtype(dtype))


def _key_part(entry: object) -> str:
    """Render one JAX pytree key entry as a plain path component."""
    for attr in ("key", "name", "idx"):
        if hasattr(entry, attr):
            return str(getattr(entry, attr))
    return str(entry)


def _leaf_dtypes(tree: PyTree) -> dict[str, str]:
    """The dtype name of every leaf of ``tree`` that has one, keyed by its path joined with ``/``.

    Leaves without a dtype, such as strings and Python numbers, are left out. Arrays,
    ``jax.ShapeDtypeStruct``, and Orbax V1's array metadata leaves all qualify.
    """
    return {
        "/".join(_key_part(part) for part in path): _dtype_name(dtype)
        for path, leaf in jax.tree_util.tree_leaves_with_path(tree)
        if (dtype := getattr(leaf, "dtype", None)) is not None
    }


def _dtype_mismatches(item: str, saved: Mapping[str, str], tree: PyTree) -> list[DtypeMismatch]:
    """The leaves of one item's ``tree`` whose dtype differs from the saved array's.

    ``tree`` is the item's template before a restore, or the restored item after one. A leaf
    the checkpoint lacks is left to Orbax's own structure check.
    """
    return [
        DtypeMismatch(item=item, leaf=leaf, saved=saved[leaf], restored=name)
        for leaf, name in _leaf_dtypes(tree).items()
        if leaf in saved and saved[leaf] != name
    ]


def _check_max_to_keep(max_to_keep: int | None) -> None:
    """Validate ``max_to_keep`` before opening storage."""
    if max_to_keep is None:
        return
    if isinstance(max_to_keep, bool) or max_to_keep < 0:
        raise ValueError("max_to_keep must be a non-negative integer or None")


def _check_best(best: tuple[str, BestMode] | None) -> None:
    """Validate ``best=(metric, mode)`` before opening storage."""
    if best is None:
        return
    metric, mode = best
    if not metric.strip() or mode not in ("min", "max"):
        raise ValueError("best requires a nonempty metric and mode 'min' or 'max'")


_X64_RESTORE_LOCK = threading.RLock()


@contextlib.contextmanager
def _sync_x64_for_restore() -> Generator[None]:
    """Align global ``jax_enable_x64`` with the caller's thread-local override during restore.

    When ``uvloop`` is installed, Orbax V1 runs nested ``asyncio_utils.run_sync`` on a worker
    thread that reads JAX's global ``jax_enable_x64`` flag rather than a thread-local
    ``with jax.enable_x64(...):`` context. A module lock serializes the temporary global update
    so concurrent restores cannot interleave or invert the process-global default.
    """
    with _X64_RESTORE_LOCK:
        active = bool(jax.enable_x64.value)
        global_before = bool(jax.enable_x64.get_global())
        if active == global_before:
            yield
            return
        jax.config.update("jax_enable_x64", active)
        try:
            yield
        finally:
            jax.config.update("jax_enable_x64", global_before)


def _unwrap_template_error(exc: KeyError) -> ValueError | None:
    """Return a fresh acyclic ``ValueError`` when Orbax wrapped a template mismatch."""
    cause = exc.__cause__
    if isinstance(cause, ValueError):
        return ValueError(str(cause))
    return None


def _read_json_checkpointable(
    directory: Path,
    checkpointer: ocp.training.Checkpointer,
    step: int,
    item: str,
) -> object:
    """Read a ``JsonHandler`` sidecar directly when ``data.json`` is present.

    Reading the finalized JSON file avoids spinning up Orbax V1's async load
    pipeline for small sidecar records (``metadata`` and ``dtypes``). Falls back
    to ``checkpointer.load_checkpointables`` if the sidecar uses another
    ``JsonHandler`` filename.
    """
    path = directory / str(step) / item / _JSON_HANDLER_FILENAME
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    restored = checkpointer.load_checkpointables(step, abstract_checkpointables={item: None})
    return restored[item]


class _UnscoredCheckpoint:
    """Mask metrics on a checkpoint whose recorded metrics do not score the active metric."""

    metrics: None = None

    def __init__(self, wrapped: object) -> None:
        self._wrapped = wrapped

    def __getattr__(self, name: str) -> object:
        return getattr(self._wrapped, name)


class _ScoredBestN:
    """Delegate to Orbax V1 ``BestN`` while ignoring steps missing the configured metric."""

    def __init__(self, metric: str, mode: BestMode) -> None:
        self._metric = metric

        def score(values: PyTree) -> float:
            return float(values[metric])

        self._policy = ocp.training.preservation_policies.BestN(
            get_metric_fn=score,
            reverse=mode == "min",
            n=1,
            keep_checkpoints_without_metrics=False,
        )

    def _has_finite_metric(self, metrics: object) -> bool:
        if not isinstance(metrics, Mapping) or self._metric not in metrics:
            return False
        try:
            return math.isfinite(float(metrics[self._metric]))
        except (TypeError, ValueError):
            return False

    def should_preserve(
        self,
        checkpoints: Sequence[object],
        *,
        context: object,
    ) -> Sequence[bool]:
        """Preserve the best step among those carrying a finite value for ``metric``."""
        filtered = [
            info
            if self._has_finite_metric(getattr(info, "metrics", None))
            else _UnscoredCheckpoint(info)
            for info in checkpoints
        ]
        return self._policy.should_preserve(filtered, context=context)  # type: ignore[arg-type]


class OrbaxCheckpointStore:
    """Orbax V1-backed :class:`CheckpointStore`.

    Wraps :class:`orbax.checkpoint.v1.training.Checkpointer` with step-int addressing,
    retention by ``max_to_keep`` and optional ``best`` preservation, and native async saves.
    The checkpointer is opened on first use, so constructing a store writes nothing; the
    directory appears with the first save. The store doubles as a context manager so backend
    resources are released deterministically::

        with OrbaxCheckpointStore(path, max_to_keep=5, best=("loss", "min")) as store:
            store.save(step, {"model": nnx.state(model)}, metrics={"loss": loss})
    """

    def __init__(
        self,
        directory: str | Path,
        *,
        max_to_keep: int | None = 5,
        best: tuple[str, BestMode] | None = None,
    ) -> None:
        """Remember where the checkpoints live and how many to keep.

        Args:
            directory: Directory the checkpoints are stored under; created on the first save.
            max_to_keep: How many of the newest steps Orbax retains; ``None`` keeps every one.
            best: Also preserve one best checkpoint for ``(metric, mode)`` by composing Orbax
                V1's native ``LatestN`` and ``BestN`` preservation policies. Tied best values
                preserve the newest tied checkpoint. Unscored steps qualify only for newest
                retention.

        Raises:
            ValueError: If ``directory`` is empty or whitespace-only, ``max_to_keep`` is
                negative or a boolean, or ``best`` does not name a metric and a valid mode.
        """
        if not str(directory).strip():
            raise ValueError("Checkpoint directory cannot be empty")
        _check_max_to_keep(max_to_keep)
        _check_best(best)
        self.directory = Path(directory).resolve()
        self.max_to_keep = max_to_keep
        self.best = best
        self._checkpointer: ocp.training.Checkpointer | None = None
        self._pending: tuple[int, int | None, ocp.AsyncResponse[bool]] | None = None
        self._error_observed: bool = False

    def __enter__(self) -> Self:
        """Enter the context manager."""
        return self

    def __exit__(self, *_exc_info: object) -> None:
        """Close the backend on context exit."""
        self.close()

    def _preservation_policy(
        self,
    ) -> (
        ocp.training.preservation_policies.LatestN
        | ocp.training.preservation_policies.AnyPreservationPolicy
    ):
        """Build the Orbax V1 preservation policy for ``max_to_keep`` and ``best``."""
        keep_policies = ocp.training.preservation_policies
        latest = keep_policies.LatestN(n=self.max_to_keep)
        if self.best is None:
            return latest
        metric, mode = self.best
        return keep_policies.AnyPreservationPolicy(
            [latest, _ScoredBestN(metric, mode)]  # type: ignore[list-item]
        )

    def _open(self) -> ocp.training.Checkpointer:
        """The Orbax V1 checkpointer, opened on first use."""
        if self._checkpointer is None:
            context = ocp.Context()
            registry = ocp.handlers.local_registry(include_global_registry=True)
            registry.add(ocp.handlers.JsonHandler, checkpointable_name=METADATA_ITEM)
            registry.add(ocp.handlers.JsonHandler, checkpointable_name=DTYPES_ITEM)
            context.checkpointables.registry = registry
            save_policy = ocp.training.save_decision_policies.FixedIntervalPolicy(1)
            # Orbax 0.12.13's built-in policy classes type their callback argument as
            # PolicyCheckpointInfo while Checkpointer's protocol names CheckpointMetadata.
            self._checkpointer = ocp.training.Checkpointer(
                str(self.directory),
                context=context,
                save_decision_policy=save_policy,  # type: ignore[arg-type]
                preservation_policy=self._preservation_policy(),  # type: ignore[arg-type]
            )
            logger.info("Opened OrbaxCheckpointStore at %s", self.directory)
        return self._checkpointer

    def _steps(self) -> list[int]:
        self.wait_until_finished()
        if self._checkpointer is None and not self.directory.exists():
            return []
        return sorted(int(checkpoint.step) for checkpoint in self._open().checkpoints)

    def _require_step(self, step: int) -> ocp.training.Checkpointer:
        """The checkpointer, once ``step`` is known to exist.

        Args:
            step: The step that must exist.

        Returns:
            The open Orbax V1 checkpointer.

        Raises:
            CheckpointNotFoundError: If the store holds no checkpoint at ``step``.
        """
        if step not in self._steps():
            raise CheckpointNotFoundError(step, self.directory)
        return self._open()

    def _admit_write(self, step: int, *, overwrite: bool) -> int | None:
        """Check the write rules for ``step`` and return the latest step before the write.

        An existing step is refused unless ``overwrite`` is set; a new step below the latest
        is refused, since a store's steps only grow.

        Args:
            step: The step about to be written.
            overwrite: Whether an existing step is replaced.

        Returns:
            The latest step the store held before the write, or ``None`` for an empty store.

        Raises:
            CheckpointNotWrittenError: If ``step`` is written and ``overwrite`` is false, or
                below the latest step.
        """
        steps = self._steps()
        latest = steps[-1] if steps else None
        if step in steps:
            if not overwrite:
                raise CheckpointNotWrittenError(step=step, latest_step=latest, reason="exists")
            # Delete before save_checkpointables_async so Orbax V1's internal overwrite path
            # does not re-enter its non-reentrant Context and drop the custom handler registry.
            self._open().delete(step)
        elif latest is not None and step < latest:
            raise CheckpointNotWrittenError(step=step, latest_step=latest, reason="below_latest")
        return latest

    def _checkpoint_metrics(
        self, metrics: Mapping[str, float] | None
    ) -> tuple[dict[str, float], dict[str, JsonValue] | None]:
        """Admit the ranking metric and retain all record metrics separately."""
        checked = {name: float(value) for name, value in (metrics or {}).items()}
        if self.best is None or self.best[0] not in checked:
            return checked, None
        metric = self.best[0]
        if not math.isfinite(checked[metric]):
            raise ValueError("best checkpoint metric must be finite")
        return checked, {metric: checked[metric]}

    def _raw_metadata(
        self, checkpointer: ocp.training.Checkpointer, step: int
    ) -> dict[str, JsonValue]:
        payload = _read_json_checkpointable(self.directory, checkpointer, step, METADATA_ITEM)
        return _JSON_OBJECT.validate_python(payload, strict=True)

    def _recorded_dtypes(
        self, checkpointer: ocp.training.Checkpointer, step: int
    ) -> dict[str, dict[str, str]]:
        """The ``dtypes`` item of ``step``; empty for a checkpoint written without one."""
        if not (self.directory / str(step) / DTYPES_ITEM).is_dir():
            return {}
        payload = _read_json_checkpointable(self.directory, checkpointer, step, DTYPES_ITEM)
        return _RECORDED_DTYPES.validate_python(payload, strict=True)

    def save(  # noqa: DOC502  # admission errors are raised by save_async and wait_until_finished
        self,
        step: int,
        items: Mapping[str, PyTree],
        *,
        epoch: int | None = None,
        metrics: Mapping[str, float] | None = None,
        producer: Producer | None = None,
        extra: Mapping[str, JsonValue] | None = None,
        overwrite: bool = False,
    ) -> Path:
        """Write ``items`` at ``step`` and wait for completed native persistence.

        Args:
            step: Non-negative step the checkpoint is addressed by.
            items: The pytrees to write, by item name (one of
                :data:`~substrax.checkpoint.metadata.ITEM_NAMES`).
            epoch: The epoch the step falls in, when the caller counts epochs.
            metrics: Scalar metrics recorded for ``best_step`` and best preservation.
            producer: The library writing the checkpoint.
            extra: The caller's own JSON values, under keys that are not fields of the record.
            overwrite: Replace an existing checkpoint at ``step`` instead of refusing.

        Returns:
            The checkpoint's directory, ``directory / str(step)``.

        Raises:
            ValueError: If ``step`` is negative or a boolean, ``items`` is empty or names an
                unknown item, ``extra`` is not valid JSON or shadows a reserved key, or the
                ranking metric is non-finite.
            CheckpointNotWrittenError: If ``step`` is already written and ``overwrite`` is
                false, if it is below the latest step, or if Orbax declines the write.
        """
        path = self.save_async(
            step,
            items,
            epoch=epoch,
            metrics=metrics,
            producer=producer,
            extra=extra,
            overwrite=overwrite,
        )
        self.wait_until_finished()
        logger.info("Saved checkpoint step %s with items %s", step, tuple(items))
        return path

    def save_async(
        self,
        step: int,
        items: Mapping[str, PyTree],
        *,
        epoch: int | None = None,
        metrics: Mapping[str, float] | None = None,
        producer: Producer | None = None,
        extra: Mapping[str, JsonValue] | None = None,
        overwrite: bool = False,
    ) -> Path:
        """Capture ``items`` natively, then persist in Orbax V1's background worker.

        Keep this store open until :meth:`wait_until_finished` or :meth:`close` completes.
        The returned path identifies a submitted save, not completed publication. Orbax owns
        the blocking device-to-host capture needed before donating arrays to a subsequent
        update.

        Args:
            step: Non-negative step the checkpoint is addressed by.
            items: Named pytrees to capture.
            epoch: The epoch the step falls in.
            metrics: Scalar metrics recorded for ``best_step`` and best preservation.
            producer: The library writing the checkpoint.
            extra: Caller-owned JSON metadata.
            overwrite: Replace an existing step instead of refusing it.

        Returns:
            The submitted checkpoint's directory. Completion must be observed before use.

        Raises:
            ValueError: If the step, items, metadata, or configured ranking metric is invalid.
            CheckpointNotWrittenError: If the write is refused by admission or Orbax.
        """
        if isinstance(step, bool) or step < 0:
            raise ValueError("Step must be a non-negative integer")
        names = check_item_names(items)
        # Detach nested JSON before native persistence runs in the background.
        checked_extra = _JSON_OBJECT.validate_python(check_extra(extra), strict=True)
        checked_metrics, ranked_metrics = self._checkpoint_metrics(metrics)

        metadata = CheckpointMetadata(
            step=step,
            epoch=epoch,
            items=names,
            libraries=library_versions(),
            producer=producer,
            metrics=checked_metrics,
            extra=checked_extra,
            created_at=now_iso(),
        )
        dtypes = {name: _leaf_dtypes(items[name]) for name in names}
        checkpointables: dict[str, PyTree] = {
            **{name: items[name] for name in names},
            METADATA_ITEM: metadata.to_dict(),
            DTYPES_ITEM: dtypes,
        }
        latest = self._admit_write(step, overwrite=overwrite)
        checkpointer = self._open()
        response = checkpointer.save_checkpointables_async(
            step,
            checkpointables,
            force=True,
            overwrite=False,
            metrics=ranked_metrics,
        )
        if response is None:
            raise CheckpointNotWrittenError(step=step, latest_step=latest, reason="rejected")
        self._pending = (step, latest, response)
        self._error_observed = False
        logger.info("Started checkpoint step %s with items %s", step, names)
        return self.directory / str(step)

    def wait_until_finished(self) -> None:  # noqa: DOC503  # re-raises pending write errors
        """Observe native completion and propagate pending write errors without opening a store.

        Reads and subsequent write admissions also drain the preceding save. An asynchronous
        caller can overlap computation with persistence, then explicitly observe completion.

        Raises:
            CheckpointNotWrittenError: If Orbax reports that a submitted save did not write.
        """
        if self._pending is not None:
            step, latest, response = self._pending
            self._pending = None
            try:
                written = response.result()
            except BaseException:
                self._error_observed = True
                # Clear the calling thread's finalize-thread exception flag so subsequent
                # operations or close() on this store are not poisoned by the observed failure.
                if self._checkpointer is not None:
                    with contextlib.suppress(Exception):
                        self._checkpointer.wait()
                raise
            if not written:
                raise CheckpointNotWrittenError(step=step, latest_step=latest, reason="rejected")
        if self._checkpointer is not None and not self._error_observed:
            try:
                self._checkpointer.wait()
            except BaseException:
                self._error_observed = True
                raise

    def _refuse_dtype_changes(
        self,
        step: int,
        trees: Mapping[str, PyTree],
        recorded: Mapping[str, Mapping[str, str]],
        *,
        restored: bool,
    ) -> None:
        """Raise when an item would come back with another dtype than it was saved with.

        An item's saved dtypes come from ``recorded``, the ``dtypes`` JSON checkpointable,
        when present, and otherwise from Orbax V1's per-item metadata.

        Args:
            step: The checkpoint's step.
            trees: Each item's template, or restored tree, keyed by item name.
            recorded: The recorded dtypes by item.
            restored: Whether ``trees`` are restored items, whose dtypes this process chose.

        Raises:
            CheckpointDtypeMismatchError: If any leaf's dtype differs from the saved array's.
        """
        mismatches: list[DtypeMismatch] = []
        step_dir = str(self.directory / str(step))
        for item, tree in trees.items():
            saved = recorded.get(item)
            if saved is None:
                item_meta = ocp.metadata(step_dir, checkpointable_name=item)
                saved = _leaf_dtypes(item_meta.metadata)
            mismatches += _dtype_mismatches(item, saved, tree)
        if mismatches:
            raise CheckpointDtypeMismatchError(
                step=step,
                mismatches=tuple(mismatches),
                x64_disabled=restored and not jax.config.jax_enable_x64,
            )

    def _read_items(
        self,
        checkpointer: ocp.training.Checkpointer,
        step: int,
        metadata: CheckpointMetadata,
        templates: dict[str, PyTree],
    ) -> Checkpoint:
        """Read every item of the checkpoint, each onto its template where given."""
        abstract_checkpointables = {name: templates.get(name) for name in metadata.items}
        try:
            with _sync_x64_for_restore():
                restored = checkpointer.load_checkpointables(
                    step, abstract_checkpointables=abstract_checkpointables
                )
        except KeyError as exc:
            unwrapped = _unwrap_template_error(exc)
            if unwrapped is not None:
                raise unwrapped from exc
            raise
        items = {name: restored[name] for name in metadata.items}
        return Checkpoint(step=step, items=items, metadata=metadata)

    def _restore_items(
        self,
        checkpointer: ocp.training.Checkpointer,
        step: int,
        raw: Mapping[str, JsonValue],
        *,
        templates: dict[str, PyTree],
        cast_dtypes: bool,
    ) -> Checkpoint:
        """Read the checkpoint, comparing every item's dtypes with the saved ones.

        Templates are compared before any array is read; items without one after.
        """
        metadata = CheckpointMetadata.from_dict(raw)
        missing = sorted(set(templates) - set(metadata.items))
        if missing:
            raise ValueError(
                f"templates name items the checkpoint lacks: {missing}; "
                f"step {step} holds {list(metadata.items)}"
            )
        if cast_dtypes:
            return self._read_items(checkpointer, step, metadata, templates)
        recorded = self._recorded_dtypes(checkpointer, step)
        self._refuse_dtype_changes(step, templates, recorded, restored=False)
        checkpoint = self._read_items(checkpointer, step, metadata, templates)
        untemplated = {
            name: tree for name, tree in checkpoint.items.items() if name not in templates
        }
        self._refuse_dtype_changes(step, untemplated, recorded, restored=True)
        return checkpoint

    def restore(  # noqa: DOC502  # raised by _require_step, the format reader and Orbax
        self,
        step: int,
        *,
        templates: Mapping[str, PyTree] | None = None,
        cast_dtypes: bool = False,
    ) -> Checkpoint:
        """Read the checkpoint at ``step``.

        Args:
            step: The step to read.
            templates: Pytrees by item name; each named item is restored onto its template's
                leaves (device placement included), and an item without a template comes back
                as stored. Leaves may be arrays or ``jax.ShapeDtypeStruct``.
            cast_dtypes: Accept an array coming back with another dtype than it was saved with:
                cast to its template leaf's, or, without a template, a 64-bit array at 32 bits
                while jax's x64 mode is off. Without it, either is refused.

        Returns:
            The restored items and the checkpoint's metadata.

        Raises:
            CheckpointNotFoundError: If the store holds no checkpoint at ``step``.
            UnsupportedCheckpointError: If the checkpoint is in another format than the one
                this substrax reads, or is not a substrax checkpoint.
            CheckpointDtypeMismatchError: If an array would come back with another dtype than
                it was saved with and ``cast_dtypes`` is false.
            ValueError: If ``templates`` names an item the checkpoint lacks, or a template's
                tree does not match the checkpoint's.
        """
        checkpointer = self._require_step(step)
        raw = self._raw_metadata(checkpointer, step)
        return self._restore_items(
            checkpointer, step, raw, templates=dict(templates or {}), cast_dtypes=cast_dtypes
        )

    def read_metadata(  # noqa: DOC502  # raised by _require_step and from_dict
        self, step: int
    ) -> CheckpointMetadata:
        """Read the metadata record of ``step`` without its items.

        Args:
            step: The step to read.

        Returns:
            The metadata record.

        Raises:
            CheckpointNotFoundError: If the store holds no checkpoint at ``step``.
            UnsupportedCheckpointError: If the checkpoint is in another format than the one
                this substrax reads, or is not a substrax checkpoint.
        """
        checkpointer = self._require_step(step)
        return CheckpointMetadata.from_dict(self._raw_metadata(checkpointer, step))

    def list_steps(self) -> list[int]:
        """Every step held, ascending."""
        return self._steps()

    def latest_step(self) -> int | None:
        """The newest step, or ``None`` for an empty store."""
        steps = self._steps()
        return steps[-1] if steps else None

    def best_step(self, metric: str, *, mode: BestMode = "min") -> int | None:
        """The step whose ``metric`` is the lowest (``"min"``) or highest (``"max"``).

        Steps whose metadata lacks the metric are skipped.

        Args:
            metric: The metric name, as recorded in each step's ``metrics``.
            mode: ``"min"`` for the lowest value, ``"max"`` for the highest.

        Returns:
            The best step, or ``None`` when no step records the metric.

        Raises:
            ValueError: If ``mode`` is neither ``"min"`` nor ``"max"``.
        """
        if mode not in ("min", "max"):
            raise ValueError(f"mode must be 'min' or 'max', got {mode!r}")
        scored = [
            (step, value)
            for step in self._steps()
            if (value := self.read_metadata(step).metrics.get(metric)) is not None
        ]
        if not scored:
            return None
        chooser = min if mode == "min" else max
        return chooser(scored, key=lambda pair: pair[1])[0]

    def delete(self, step: int) -> None:  # noqa: DOC502  # raised by _require_step
        """Remove the checkpoint at ``step``.

        Args:
            step: The step to remove.

        Raises:
            CheckpointNotFoundError: If the store holds no checkpoint at ``step``.
        """
        self._require_step(step).delete(step)
        logger.info("Deleted checkpoint step %s", step)

    def close(self) -> None:  # noqa: DOC503  # re-raises pending write errors
        """Wait for pending native writes and release the checkpointer, propagating errors.

        Raises:
            CheckpointNotWrittenError: If a pending save reports that Orbax did not write it.
        """
        checkpointer = self._checkpointer
        pending = self._pending
        error_observed = self._error_observed
        self._checkpointer = None
        self._pending = None
        self._error_observed = False
        if checkpointer is None:
            return
        if pending is None:
            if error_observed:
                with contextlib.suppress(Exception):
                    checkpointer.wait()
            checkpointer.close()
            logger.info("Closed OrbaxCheckpointStore at %s", self.directory)
            return
        step, latest, response = pending
        try:
            written = response.result()
        except BaseException:
            with contextlib.suppress(Exception):
                checkpointer.wait()
            checkpointer.close()
            raise
        checkpointer.close()
        logger.info("Closed OrbaxCheckpointStore at %s", self.directory)
        if not written:
            raise CheckpointNotWrittenError(step=step, latest_step=latest, reason="rejected")
