"""``while_loop`` and ``scan`` with a choice of differentiable lowering, buffers and checkpoints.

Ported from ``patrick-kidger/equinox`` (``b112222``, Apache-2.0,
``equinox/internal/_loop/loop.py:1-236``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal

import jax
import jax.ad_checkpoint
import jax.numpy as jnp
import jax.tree_util as jtu
from jax import lax

from substrax.control_flow.bounded import bounded_while_loop
from substrax.control_flow.checkpointed import checkpointed_while_loop
from substrax.control_flow.common import common_rewrite
from substrax.typing import PyTree
from substrax.validation import validate_non_negative_int, validate_positive_int


def _validate_remat_fields(
    policy: object, checkpoint_name_tag: object, prevent_cse: object
) -> None:
    """Validate runtime types and values of :class:`RematConfig` fields."""
    if policy is not None and not callable(policy):
        raise TypeError(f"policy must be callable or None, got {type(policy).__name__}")
    if checkpoint_name_tag is not None:
        if not isinstance(checkpoint_name_tag, str):
            raise TypeError(
                "checkpoint_name_tag must be a str or None, "
                f"got {type(checkpoint_name_tag).__name__}"
            )
        if not checkpoint_name_tag:
            raise ValueError("checkpoint_name_tag must be a non-empty string")
    if not isinstance(prevent_cse, bool):
        raise TypeError(f"prevent_cse must be a bool, got {type(prevent_cse).__name__}")


@dataclass(frozen=True, slots=True, kw_only=True)
class RematConfig:
    """Rematerialization policy and optional carry checkpoint tag for :func:`scan`.

    Attributes:
        policy: Optional ``jax.checkpoint`` policy callable (such as
            ``jax.checkpoint_policies.dots_with_no_batch_dims_saveable`` or
            ``jax.checkpoint_policies.save_and_offload_only_these_names(...)``); ``None`` uses
            ``jax.checkpoint``'s default policy (save nothing).
        checkpoint_name_tag: Optional name applied to each step's input carry via
            :func:`jax.ad_checkpoint.checkpoint_name` before invoking the step body so
            name-based save/offload policies can save or offload the carry residual
            consumed during backward differentiation.
        prevent_cse: Forwarded to :func:`jax.checkpoint` (defaults to ``False``, matching JAX's
            recommendation inside scanned bodies).
    """

    policy: Callable[..., bool] | None = None
    checkpoint_name_tag: str | None = None
    prevent_cse: bool = False

    def __post_init__(self) -> None:  # noqa: DOC502  # raised by _validate_remat_fields
        """Validate policy callable, checkpoint tag string, and boolean flag.

        Raises:
            TypeError: If ``policy`` is neither ``None`` nor callable, ``checkpoint_name_tag``
                is neither ``None`` nor a ``str``, or ``prevent_cse`` is not a ``bool``.
            ValueError: If ``checkpoint_name_tag`` is an empty string.
        """
        _validate_remat_fields(self.policy, self.checkpoint_name_tag, self.prevent_cse)


def while_loop[Carry](  # noqa: DOC503  # TypeError raised via substrax.validation
    cond_fun: Callable[[Carry], Any],
    body_fun: Callable[[Carry], Carry],
    init_val: Carry,
    *,
    max_steps: int | None = None,
    buffers: Callable[[Carry], Any] | None = None,
    kind: Literal["lax", "checkpointed", "bounded"],
    checkpoints: int | None = None,
    base: int = 16,
) -> Carry:
    """Run a while loop that is reverse-mode differentiable, checkpointed and writes in place.

    Supports (1) reverse-mode autodifferentiation, (2) online checkpointing schemes and (3)
    efficient in-place scatters, where XLA would otherwise tend to make copies.

    With ``kind="lax"`` the loop is efficiently forward-mode autodifferentiable but not
    reverse-mode. With ``kind="checkpointed"`` it is efficiently reverse-mode
    autodifferentiable but not forward-mode, and all ``buffers`` are write-only inside the
    loop. With ``kind="bounded"`` it is differentiable in both modes, but needs an ``int``
    ``max_steps``, and time and memory grow with ``max_steps``.

    Buffers are subject to two restrictions, which are not checked: never write to the same
    location twice (not even before the loop: ``xs.at[0].set(x).at[0].set(y)`` followed by
    ``while_loop(cond, body, xs, buffers=lambda xs: xs)`` is not allowed), and only read
    (``buf[i]``) from locations already written (``buf.at[i].set(...)``). Violating either
    gives incorrect gradients.

    Args:
        cond_fun: As ``lax.while_loop``.
        body_fun: As ``lax.while_loop``.
        init_val: As ``lax.while_loop``.
        max_steps: A bound on the number of steps, after which the loop stops
            unconditionally; ``None`` for arbitrarily many.
        buffers: Selects the buffers of a value: every leaf of
            ``tree_leaves(buffers(init_val))`` must be an array, and becomes a buffer
            supporting only ``[]`` and ``.at[].set()``, written without spurious copies. Avoid
            in-place updates to anything that is not a buffer.
        kind: The loop lowered to: ``"lax"``, ``"checkpointed"`` or ``"bounded"``.
        checkpoints: Only for ``kind="checkpointed"``: the number of checkpoints, or ``None``
            to derive it from ``max_steps``.
        base: Only for ``kind="bounded"``: run time increases slightly as ``base`` increases,
            and compilation time decreases substantially as
            ``math.ceil(math.log(max_steps, base))`` decreases.

    Returns:
        The final value, as ``lax.while_loop``.

    Raises:
        TypeError: If ``max_steps``, ``checkpoints``, or ``base`` is a ``bool``, non-integer,
            or tracer.
        ValueError: If ``kind`` is not one of the three, ``kind`` is ``"bounded"`` without
            ``max_steps``, ``max_steps < 0``, ``checkpoints < 1``, or ``base < 2``.
    """
    if max_steps is not None:
        max_steps = validate_non_negative_int(max_steps, "max_steps")
    if kind == "lax":
        del kind, checkpoints, base
        cond_fun_, body_fun_, init_val_, _ = common_rewrite(
            cond_fun, body_fun, init_val, max_steps, buffers, makes_false_steps=False
        )
        del cond_fun, body_fun, init_val
        _, _, _, final_val = lax.while_loop(cond_fun_, body_fun_, init_val_)
        return final_val
    if kind == "checkpointed":
        del kind, base
        return checkpointed_while_loop(
            cond_fun,
            body_fun,
            init_val,
            max_steps=max_steps,
            buffers=buffers,
            checkpoints=checkpoints,
        )
    if kind == "bounded":
        del kind, checkpoints
        if max_steps is None:
            raise ValueError("kind='bounded' requires `max_steps` to be specified")
        return bounded_while_loop(
            cond_fun,
            body_fun,
            init_val,
            max_steps=max_steps,
            buffers=buffers,
            base=base,
        )
    raise ValueError(f"Unrecognised kind of while loop '{kind}'")


def _wrap_scan_step[Carry, X, Y](
    f: Callable[[Carry, X], tuple[Carry, Y]],
    remat: RematConfig | None,
) -> Callable[[Carry, X], tuple[Carry, Y]]:
    """Wrap a scan step with optional carry checkpoint naming and ``jax.checkpoint``."""
    if remat is None:
        return f
    step_fn = f
    if remat.checkpoint_name_tag is not None:
        tag = remat.checkpoint_name_tag

        def _tagged_step(carry: Carry, x: X) -> tuple[Carry, Y]:
            tagged_carry = jax.ad_checkpoint.checkpoint_name(carry, tag)
            return f(tagged_carry, x)

        step_fn = _tagged_step
    return jax.checkpoint(step_fn, policy=remat.policy, prevent_cse=remat.prevent_cse)


def scan[Carry, X, Y](  # noqa: DOC502  # raised by _scan_length
    f: Callable[[Carry, X], tuple[Carry, Y]],
    init: Carry,
    xs: X,
    length: int | None = None,
    *,
    buffers: Callable[[Carry], Any] | None = None,
    kind: Literal["lax", "checkpointed"],
    checkpoints: int | Literal["all"] | None = None,
    remat: RematConfig | None = None,
) -> tuple[Carry, Y]:
    """Run ``jax.lax.scan``, optionally checkpointed to reduce memory.

    With ``kind="lax"`` this is ``lax.scan``. With ``kind="checkpointed"`` the scan is a
    checkpointed ``while_loop``, which reduces memory and is not forward-mode
    autodifferentiable. ``buffers`` is subject to the restrictions of ``while_loop``.

    Args:
        f: As ``jax.lax.scan``.
        init: As ``jax.lax.scan``.
        xs: As ``jax.lax.scan``.
        length: As ``jax.lax.scan``.
        buffers: Selects the buffers of a carry: every leaf of ``tree_leaves(buffers(init))``
            must be an array, and becomes a buffer supporting only ``[]`` and ``.at[].set()``,
            written without spurious copies. Avoid in-place updates to anything that is not a
            buffer.
        kind: The scan lowered to: ``"lax"`` or ``"checkpointed"``.
        checkpoints: Only for ``kind="checkpointed"``: the number of checkpoints, ``None`` for
            a number proportional to ``sqrt(length)``, or ``"all"`` to checkpoint every step.
        remat: Optional :class:`RematConfig` wrapping each scan step with ``jax.checkpoint``
            (and optional ``checkpoint_name`` carry tagging) for both ``"lax"`` and
            ``"checkpointed"`` lowerings.

    Returns:
        As ``jax.lax.scan``.

    Raises:
        ValueError: If the leading axes of ``xs`` and ``length`` disagree.
    """
    init, xs = jtu.tree_map(jnp.asarray, (init, xs))
    step_fn = _wrap_scan_step(f, remat)

    if kind == "lax":
        return lax.scan(step_fn, init, xs, length)

    length = _scan_length(xs, length)

    if checkpoints == "all":
        checkpoints = length

    def cond_fun(val: PyTree) -> bool:
        """Always continue; ``max_steps`` ends the scan."""
        del val
        return True

    def body_fun(val: PyTree) -> PyTree:
        """Apply ``step_fn`` at index ``i`` and write its output into ``ys``."""
        i, carry, ys = val
        x = jtu.tree_map(lambda z: z[i], xs)
        carry, y = step_fn(carry, x)
        ys = jtu.tree_map(lambda z, zs: zs.at[i].set(z), y, ys)
        return i + 1, carry, ys

    x0 = jtu.tree_map(lambda z: z[0], xs)
    _, y0_shape = jax.eval_shape(step_fn, init, x0)
    ys = jtu.tree_map(lambda z: jnp.empty((length, *z.shape), z.dtype), y0_shape)
    init_val = (0, init, ys)

    _, carry, ys = checkpointed_while_loop(
        cond_fun,
        body_fun,
        init_val,
        buffers=_scan_buffers(buffers, init),
        max_steps=length,
        checkpoints=checkpoints,
    )
    return carry, ys


def _resolve_segmented_scan_length(
    xs: PyTree | None, length: int | None, num_segments: int
) -> tuple[int, int]:
    """Validate ``num_segments`` and resolve the positive scan length for segmented scan."""
    n_seg = validate_positive_int(num_segments, "num_segments")
    if xs is None:
        return validate_positive_int(length, "length"), n_seg
    if length is not None:
        length = validate_positive_int(length, "length")
    total_steps = _scan_length(xs, length)
    if total_steps < 1:
        raise ValueError(f"segmented_remat_scan requires length >= 1, got {total_steps}")
    return total_steps, n_seg


def segmented_remat_scan[Carry, X, Y](  # noqa: DOC502  # ValueError raised via _resolve_segmented_scan_length
    f: Callable[[Carry, X], tuple[Carry, Y]],
    init: Carry,
    xs: X | None = None,
    *,
    length: int | None = None,
    num_segments: int,
    policy: Callable[..., bool] | None = None,
    prevent_cse: bool = False,
) -> tuple[Carry, Y]:
    """Run a two-level ``jax.remat`` segmented ``lax.scan`` with ``O(num_segments)`` memory.

    Partitions ``length`` sequential steps into ``min(num_segments, length)`` outer segments,
    each wrapped in ``jax.remat`` (defaulting to ``jax.checkpoint_policies.nothing_saveable``
    with ``prevent_cse=False``), so peak reverse-mode memory scales with
    ``num_segments + ceil(length / num_segments)`` instead of ``length``. When ``length`` is
    not divisible by ``num_segments``, trailing padded steps skip ``f`` via ``lax.cond``
    (preserving exact forward values and reverse-mode gradients even at singular terminal
    states) and slice outputs back to ``length``.

    When ``xs is None``, ``f`` receives the ``int32`` step index ``k`` in ``[0, length)``.

    Args:
        f: Scan step function ``(carry, x_or_idx) -> (next_carry, y)``.
        init: Initial carry PyTree.
        xs: Optional per-step input PyTree with leading axis ``length``; if ``None``, ``f`` is
            passed the scalar ``int32`` step index ``k``.
        length: Total number of steps (required when ``xs is None``).
        num_segments: Positive number of outer rematerialized segments (clamped to ``length``).
        policy: Optional ``jax.checkpoint`` policy callable (defaults to
            ``jax.checkpoint_policies.nothing_saveable``).
        prevent_cse: Forwarded to ``jax.remat`` (defaults to ``False``, eliminating redundant
            optimization barriers across scanned segments).

    Returns:
        Tuple ``(final_carry, ys)`` matching ``jax.lax.scan(f, init, xs, length=length)``.

    Raises:
        TypeError: If ``num_segments`` or ``length`` is a ``bool``, non-integer, or tracer.
        ValueError: If ``num_segments < 1``, ``length`` is missing or non-positive, or ``xs``
            leading axes disagree with ``length``.
    """
    total_steps, n_seg = _resolve_segmented_scan_length(xs, length, num_segments)

    init_arr = jtu.tree_map(jnp.asarray, init)
    xs_arr = None if xs is None else jtu.tree_map(jnp.asarray, xs)
    remat_policy = jax.checkpoint_policies.nothing_saveable if policy is None else policy

    nseg = min(n_seg, total_steps)
    seg_len = (total_steps + nseg - 1) // nseg
    padded_total = nseg * seg_len
    has_padding = padded_total > total_steps
    step_grid = jnp.arange(padded_total, dtype=jnp.int32).reshape((nseg, seg_len))
    last_idx = jnp.int32(total_steps - 1)
    limit_idx = jnp.int32(total_steps)

    zero_y: Any = None
    if has_padding:
        sample_x: Any = (
            jnp.int32(0) if xs_arr is None else jtu.tree_map(lambda leaf: leaf[0], xs_arr)
        )
        _, y_struct = jax.eval_shape(f, init_arr, sample_x)
        zero_y = jtu.tree_map(lambda s: jnp.zeros(s.shape, dtype=s.dtype), y_struct)

    def _inner_step(carry: Carry, k: jax.Array) -> tuple[Carry, Y]:
        safe_k = jnp.minimum(k, last_idx) if has_padding else k
        step_in: Any = safe_k if xs_arr is None else jtu.tree_map(lambda leaf: leaf[safe_k], xs_arr)
        if not has_padding:
            return f(carry, step_in)
        return lax.cond(
            k < limit_idx,
            lambda args: f(args[0], args[1]),
            lambda args: (args[0], zero_y),
            (carry, step_in),
        )

    @partial(jax.remat, policy=remat_policy, prevent_cse=prevent_cse)
    def _segment_step(carry: Carry, seg_indices: jax.Array) -> tuple[Carry, Y]:
        return lax.scan(_inner_step, carry, seg_indices)

    final_carry, ys_2d = lax.scan(_segment_step, init_arr, step_grid)
    ys_flat = jtu.tree_map(
        lambda leaf: leaf.reshape((padded_total, *leaf.shape[2:]))[:total_steps],
        ys_2d,
    )
    return final_carry, ys_flat


def _scan_length(xs: PyTree, length: int | None) -> int:
    """The scan's length, from ``xs`` and ``length``, which must agree."""
    lengths = {jnp.shape(x)[0] for x in jtu.tree_leaves(xs)}
    if length is not None:
        lengths.add(length)
    if len(lengths) == 1:
        return lengths.pop()
    raise ValueError(f"Got inconsistent lengths in scan: {lengths}.")


def _scan_buffers(
    buffers: Callable[[PyTree], Any] | None, init: PyTree
) -> Callable[[PyTree], PyTree]:
    """The checkpointed loop's buffers: the outputs and the carry's own."""
    # The loop's buffers are the scan's outputs `ys`, plus the carry's own buffers if any.
    if buffers is None:

        def _buffers(val: PyTree) -> PyTree:
            """The outputs."""
            return val[2]

        return _buffers

    node_or_nodes = buffers(init)
    is_tuple = True

    def is_leaf(node: PyTree) -> bool:
        """Whether ``node`` is the node ``buffers`` selected."""
        return node is node_or_nodes

    def _find(node: PyTree) -> None:
        """Note that ``buffers`` selected a single node."""
        nonlocal is_tuple
        if is_leaf(node):
            is_tuple = False

    jtu.tree_map(_find, init, is_leaf=is_leaf)
    if is_tuple:

        def _tuple_buffers(val: PyTree) -> PyTree:
            """The carry's selected buffers and the outputs."""
            return (*tuple(buffers(val[1])), val[2])

        return _tuple_buffers

    def _node_buffers(val: PyTree) -> PyTree:
        """The carry's selected buffer and the outputs."""
        return (buffers(val[1]), val[2])

    return _node_buffers
