"""Native Orbax V1 asynchronous capture, completion, and resource ownership."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from typing import Any, Literal

import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from orbax.checkpoint import v1 as ocp

from substrax.checkpoint import CheckpointNotWrittenError, OrbaxCheckpointStore
from substrax.typing import JsonValue


class _Weights(nnx.Module):
    """A typed native graph for the donated update."""

    def __init__(self) -> None:
        self.weight = nnx.Param(jnp.arange(4, dtype=jnp.float32))


class _DeferredJsonHandler(ocp.handlers.CheckpointableHandler[Any, Any]):
    """Gate real V1 JSON persistence through Orbax V1's public handler protocol."""

    reached: Event
    release: Event
    fail: bool = False

    def __init__(self) -> None:
        self._delegate = ocp.handlers.JsonHandler()

    async def save(self, directory: Any, checkpointable: Any) -> Any:
        reached = self.reached
        release = self.release
        should_fail = self.fail
        delegate = self._delegate

        async def gated() -> None:
            reached.set()
            if not await asyncio.to_thread(release.wait, 15):
                raise TimeoutError("test did not release metadata persistence")
            if should_fail:
                raise OSError("injected metadata persistence failure")
            background = await delegate.save(directory, checkpointable)
            await background

        return gated()

    async def load(self, directory: Any, abstract_checkpointable: Any = None) -> Any:
        return await self._delegate.load(directory, abstract_checkpointable)

    async def metadata(self, directory: Any) -> Any:
        return await self._delegate.metadata(directory)

    def is_handleable(self, checkpointable: Any) -> bool:
        return self._delegate.is_handleable(checkpointable)

    def is_abstract_handleable(self, abstract_checkpointable: Any) -> bool:
        return bool(self._delegate.is_abstract_handleable(abstract_checkpointable))


def _defer_metadata(
    monkeypatch: pytest.MonkeyPatch, reached: Event, release: Event
) -> type[_DeferredJsonHandler]:
    class _BoundHandler(_DeferredJsonHandler):
        pass

    _BoundHandler.reached = reached
    _BoundHandler.release = release
    _BoundHandler.fail = False

    native_local_registry = ocp.handlers.local_registry

    def patched_registry(*args: Any, **kwargs: Any) -> Any:
        registry = native_local_registry(*args, **kwargs)
        native_add = registry.add

        def add_override(handler_type: Any, *, checkpointable_name: str | None = None, **kw: Any):
            if checkpointable_name == "metadata" and handler_type is ocp.handlers.JsonHandler:
                return native_add(_BoundHandler, checkpointable_name=checkpointable_name, **kw)
            return native_add(handler_type, checkpointable_name=checkpointable_name, **kw)

        registry.add = add_override
        return registry

    monkeypatch.setattr(ocp.handlers, "local_registry", patched_registry)
    return _BoundHandler


def test_async_capture_allows_a_donated_update_before_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reached, release = Event(), Event()
    _defer_metadata(monkeypatch, reached, release)
    model = _Weights()

    @nnx.jit(graph=True, graph_updates=False, donate_argnums=0)
    def update(model: _Weights) -> None:
        model.weight[...] += 1

    with OrbaxCheckpointStore(tmp_path) as store:
        try:
            path = store.save_async(1, {"model": nnx.state(model)})
            assert path == tmp_path / "1"
            assert reached.wait(5), "the real V1 JSON handler did not start"
            assert not release.is_set()
            update(model)
            np.testing.assert_array_equal(model.weight[...], [1, 2, 3, 4])
        finally:
            release.set()
        store.wait_until_finished()
        restored = store.restore(1, templates={"model": nnx.state(model)})
        np.testing.assert_array_equal(restored.items["model"]["weight"][...], [0, 1, 2, 3])


def test_async_metadata_is_isolated_from_caller_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reached, release = Event(), Event()
    _defer_metadata(monkeypatch, reached, release)
    labels: list[JsonValue] = ["original"]
    extra: dict[str, JsonValue] = {"run": {"labels": labels}}
    with OrbaxCheckpointStore(tmp_path) as store:
        try:
            store.save_async(1, {"data_iterator": {"position": 1}}, extra=extra)
            assert reached.wait(5), "the real V1 JSON handler did not start"
            labels[0] = "changed"
        finally:
            release.set()
        store.wait_until_finished()
        assert store.read_metadata(1).extra == {"run": {"labels": ["original"]}}


def test_invalid_metric_write_keeps_the_completed_checkpoint(tmp_path: Path) -> None:
    with OrbaxCheckpointStore(tmp_path, best=("loss", "min")) as store:
        store.save(1, {"data_iterator": {"position": 3}}, metrics={"loss": 2.0})
        with pytest.raises(ValueError, match="must be finite"):
            store.save_async(
                1,
                {"data_iterator": {"position": 9}},
                metrics={"loss": float("nan")},
            )
    with OrbaxCheckpointStore(tmp_path, best=("loss", "min")) as reopened:
        assert reopened.list_steps() == [1]
        assert reopened.restore(1).items["data_iterator"] == {"position": 3}
        assert reopened.read_metadata(1).metrics == {"loss": 2.0}


@pytest.mark.parametrize("observe", ["wait", "close"])
def test_async_completion_errors_propagate_and_keep_the_previous_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, observe: str
) -> None:
    reached, release = Event(), Event()
    release.set()
    handler = _defer_metadata(monkeypatch, reached, release)
    store = OrbaxCheckpointStore(tmp_path)
    try:
        store.save(1, {"data_iterator": {"position": 3}})
        handler.fail = True
        store.save_async(2, {"data_iterator": {"position": 9}})
        complete = store.wait_until_finished if observe == "wait" else store.close
        with pytest.raises(OSError, match="injected metadata persistence failure"):
            complete()
    finally:
        store.close()
    with OrbaxCheckpointStore(tmp_path) as reopened:
        assert reopened.list_steps() == [1]
        assert reopened.restore(1).items["data_iterator"] == {"position": 3}


@pytest.mark.parametrize("observe", ["wait", "close"])
def test_async_false_response_raises_checkpoint_not_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, observe: str
) -> None:
    class _FalseResponse:
        def result(self, timeout: float | None = None) -> bool:
            del timeout
            return False

    store = OrbaxCheckpointStore(tmp_path)
    store.save(1, {"data_iterator": {"position": 3}})
    monkeypatch.setattr(
        ocp.training.Checkpointer,
        "save_checkpointables_async",
        lambda *_args, **_kwargs: _FalseResponse(),
    )
    store.save_async(2, {"data_iterator": {"position": 9}})
    complete = store.wait_until_finished if observe == "wait" else store.close
    with pytest.raises(CheckpointNotWrittenError) as caught:
        complete()
    assert caught.value.reason == "rejected"
    assert caught.value.latest_step == 1
    store.close()


def test_unused_wait_and_close_have_no_storage_side_effect(tmp_path: Path) -> None:
    path = tmp_path / "unused"
    store = OrbaxCheckpointStore(path)
    store.wait_until_finished()
    store.close()
    store.close()
    assert not path.exists()


@pytest.mark.parametrize("observe", ["query", "close", "save"])
def test_completion_boundaries_wait_for_native_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, observe: str
) -> None:
    reached, release = Event(), Event()
    _defer_metadata(monkeypatch, reached, release)
    store = OrbaxCheckpointStore(tmp_path)
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            try:
                if observe == "save":
                    pending = executor.submit(store.save, 1, {"data_iterator": {"position": 3}})
                else:
                    store.save_async(1, {"data_iterator": {"position": 3}})
                    pending = executor.submit(
                        store.list_steps if observe == "query" else store.close
                    )
                assert reached.wait(5), "the real V1 JSON handler did not start"
                with pytest.raises(TimeoutError):
                    pending.result(timeout=0.1)
            finally:
                release.set()
            result = pending.result(timeout=10)
            if observe == "query":
                assert result == [1]
            elif observe == "save":
                assert result == tmp_path / "1"
    finally:
        release.set()
        store.close()
    with OrbaxCheckpointStore(tmp_path) as reopened:
        assert reopened.restore(1).items["data_iterator"] == {"position": 3}


def test_async_saves_share_native_preservation_across_reopen(tmp_path: Path) -> None:
    with OrbaxCheckpointStore(tmp_path, max_to_keep=1, best=("loss", "min")) as store:
        for step, loss in ((1, 1.0), (2, 3.0), (3, 2.0)):
            store.save_async(step, {"data_iterator": {"position": step}}, metrics={"loss": loss})
        store.wait_until_finished()
    with OrbaxCheckpointStore(tmp_path, max_to_keep=1, best=("loss", "min")) as reopened:
        assert reopened.list_steps() == [1, 3]
        assert reopened.best_step("loss") == 1
        assert reopened.restore(3).items["data_iterator"] == {"position": 3}


def test_store_recovers_and_closes_backend_after_failed_async_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reached, release = Event(), Event()
    release.set()
    handler = _defer_metadata(monkeypatch, reached, release)
    store = OrbaxCheckpointStore(tmp_path)
    store.save(1, {"data_iterator": {"position": 3}})

    deleter = store._checkpointer._manager._checkpoint_deleter  # type: ignore[union-attr]
    original_close = deleter.close
    deleter_closed = False

    def tracked_close() -> None:
        nonlocal deleter_closed
        deleter_closed = True
        original_close()

    monkeypatch.setattr(deleter, "close", tracked_close)

    handler.fail = True
    store.save_async(2, {"data_iterator": {"position": 9}})
    with pytest.raises(OSError, match="injected metadata persistence failure"):
        store.wait_until_finished()

    # Subsequent operations on the same store succeed once the fault clears.
    handler.fail = False
    store.save(2, {"data_iterator": {"position": 9}})
    assert store.list_steps() == [1, 2]
    store.delete(1)
    assert store.list_steps() == [2]

    # A second failure observed directly by close() still closes backend resources.
    handler.fail = True
    store.save_async(3, {"data_iterator": {"position": 12}})
    with pytest.raises(OSError, match="injected metadata persistence failure"):
        store.close()
    assert deleter_closed


@pytest.mark.parametrize("asynchronous", [False, True])
def test_duplicate_step_refuses_before_mutation_and_preserves_state_on_reopen(
    tmp_path: Path, asynchronous: bool
) -> None:
    """Duplicate-step writes fail before mutating storage, verified by a fresh reader."""
    original = {"model": {"weight": jnp.asarray([17, 31], dtype=jnp.int32)}}
    with OrbaxCheckpointStore(tmp_path, max_to_keep=None) as store:
        store.save(1, original, metrics={"loss": 1.5}, extra={"identity": "original"})

    with OrbaxCheckpointStore(tmp_path, max_to_keep=None) as store:
        save = store.save_async if asynchronous else store.save
        for candidate in ({"model": {}}, {"model": {"weight": object()}}, {"model": {"weight": 9}}):
            with pytest.raises(CheckpointNotWrittenError) as caught:
                save(1, candidate, metrics={"loss": 0.1}, extra={"identity": "replacement"})
            assert caught.value.step == 1
            assert caught.value.latest_step == 1
            assert caught.value.reason == "exists"

    with OrbaxCheckpointStore(tmp_path, max_to_keep=None) as reopened:
        assert reopened.list_steps() == [1]
        assert reopened.latest_step() == 1
        restored = reopened.restore(1)
        assert restored.items["model"]["weight"].dtype == jnp.int32
        assert restored.items["model"]["weight"].tolist() == [17, 31]
        assert reopened.read_metadata(1).metrics == {"loss": 1.5}
        assert reopened.read_metadata(1).extra == {"identity": "original"}


@pytest.mark.parametrize("asynchronous", [False, True])
def test_failed_new_step_write_preserves_completed_step(tmp_path: Path, asynchronous: bool) -> None:
    """Failed new-step writes (empty item or unsupported leaf) leave prior steps intact."""
    original = {"model": {"weight": 17}}
    with OrbaxCheckpointStore(tmp_path, max_to_keep=None) as store:
        store.save(1, original, extra={"identity": "original"})

    with OrbaxCheckpointStore(tmp_path, max_to_keep=None) as store:

        def _write(items: dict[str, object]) -> None:
            if asynchronous:
                store.save_async(2, items)
                store.wait_until_finished()
            else:
                store.save(2, items)

        with pytest.raises(ValueError, match="Found empty item"):
            _write({"model": {}})
        with pytest.raises((KeyError, ValueError, TypeError), match=r"handler|TypeHandler"):
            _write({"model": {"weight": object()}})

    with OrbaxCheckpointStore(tmp_path, max_to_keep=None) as reopened:
        assert reopened.list_steps() == [1]
        assert reopened.restore(1).items == original
        assert reopened.read_metadata(1).extra == {"identity": "original"}


@pytest.mark.parametrize("observe", ["wait", "close"])
@pytest.mark.parametrize("max_to_keep", [None, 1])
@pytest.mark.parametrize("best", [None, ("loss", "min")])
def test_failed_metadata_on_new_step_preserves_committed_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    observe: str,
    max_to_keep: int | None,
    best: tuple[str, Literal["min", "max"]] | None,
) -> None:
    """Late metadata failure preserves committed steps under retention and allows retry."""
    reached, release = Event(), Event()
    release.set()
    handler = _defer_metadata(monkeypatch, reached, release)
    original = {"data_iterator": {"position": 3}}
    replacement = {"data_iterator": {"position": 9}}
    with OrbaxCheckpointStore(tmp_path, max_to_keep=max_to_keep, best=best) as store:
        store.save(1, original, metrics={"loss": 1.0}, extra={"identity": "original"})
        handler.fail = True
        store.save_async(2, replacement, metrics={"loss": 0.5}, extra={"identity": "second"})
        complete = store.wait_until_finished if observe == "wait" else store.close
        with pytest.raises(OSError, match="injected metadata persistence failure"):
            complete()
    with OrbaxCheckpointStore(tmp_path, max_to_keep=max_to_keep, best=best) as reopened:
        assert reopened.list_steps() == [1]
        assert reopened.restore(1).items == original
        assert reopened.read_metadata(1).metrics == {"loss": 1.0}
        assert reopened.read_metadata(1).extra == {"identity": "original"}

        # Retry step 2 after the fault clears; it must commit rather than collide with leftovers.
        handler.fail = False
        reopened.save(2, replacement, metrics={"loss": 0.5}, extra={"identity": "second"})

    with OrbaxCheckpointStore(tmp_path, max_to_keep=max_to_keep, best=best) as final:
        assert 2 in final.list_steps()
        assert final.restore(2).items == replacement
        assert final.read_metadata(2).metrics == {"loss": 0.5}
        assert final.read_metadata(2).extra == {"identity": "second"}
        if max_to_keep == 1:
            assert final.list_steps() == [2]
        else:
            assert final.list_steps() == [1, 2]
