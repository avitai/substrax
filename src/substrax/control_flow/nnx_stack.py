"""Homogeneous Flax NNX layer stack construction and cached scanned execution.

Constructs vectorized stacks of identical Flax NNX layers along leading axis ``0`` via
``nnx.split_rngs`` + ``nnx.vmap`` and scans across layers via a single ``jax.jit``-cached
:func:`substrax.control_flow.scan` that passes the module's ``GraphDef`` as a zero-leaf
PyTree and reconstructs each layer with ``nnx.merge(..., copy=True)`` for full compatibility
with both Graph Mode and Tree Mode (``graph=False``).
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import Any

import jax
from flax import nnx

from substrax.control_flow.loop import RematConfig, scan
from substrax.validation import validate_positive_int


@dataclass(frozen=True, slots=True)
class _ScanSpec[LayerT: nnx.Module, CarryT, StepXT, ConstT, OutT]:
    """Static hashable compile-time configuration for :func:`_run_scanned_nnx_stack`."""

    step_fn: Callable[[LayerT, CarryT, StepXT, ConstT, tuple[Hashable, ...]], tuple[CarryT, OutT]]
    static_args: tuple[Hashable, ...]
    length: int | None
    remat: RematConfig | None


@functools.partial(jax.jit, static_argnums=(0,))
def _run_scanned_nnx_stack[LayerT: nnx.Module, CarryT, StepXT, ConstT, OutT](
    spec: _ScanSpec[LayerT, CarryT, StepXT, ConstT, OutT],
    graphdef: nnx.GraphDef[LayerT],
    state: nnx.State[Any, Any],
    init_carry: CarryT,
    xs: StepXT,
    const_args: ConstT,
) -> tuple[CarryT, OutT]:
    """Execute a compiled homogeneous NNX layer scan with a single cached XLA program.

    Passes ``graphdef`` as a zero-leaf PyTree (compared structurally by ``jax.jit``) and
    traces ``state``, ``init_carry``, ``xs``, and ``const_args`` dynamically so repeated
    calls with updated parameters or new stack instances reuse one compiled executable.
    """

    def _raw_step(carry: CarryT, step_in: tuple[Any, StepXT]) -> tuple[CarryT, OutT]:
        block_state, step_x = step_in
        block = nnx.merge(graphdef, block_state, copy=True)
        return spec.step_fn(block, carry, step_x, const_args, spec.static_args)

    return scan(
        _raw_step,
        init_carry,
        (state, xs),
        length=spec.length,
        kind="lax",
        remat=spec.remat,
    )


def create_nnx_stack[LayerT: nnx.Module](  # noqa: DOC502  # ValueError raised via validate_positive_int
    factory: Callable[[nnx.Rngs], LayerT],
    count: int,
    *,
    rngs: nnx.Rngs,
) -> LayerT:
    """Create a vectorized stack of ``count`` homogeneous Flax NNX modules along axis ``0``.

    Wraps Flax's ``nnx.split_rngs(splits=count)`` + ``nnx.vmap(axis_size=count)`` pattern with
    positive-integer validation on ``count`` and a uniform stack layout consumed directly by
    :func:`scan_nnx_stack` under both Graph Mode and Tree Mode (``graph=False``). Each layer
    receives an independent split of every stream in ``rngs`` while sharing one compiled
    structure.

    Args:
        factory: Callable constructing one layer from a single split :class:`flax.nnx.Rngs`.
        count: Number of stacked layers (positive integer ``>= 1``).
        rngs: Parent Flax NNX PRNG container split across the ``count`` layers.

    Returns:
        Single NNX module whose state leaves have leading layer axis of size ``count``.

    Raises:
        TypeError: If ``count`` is a ``bool``, non-integer, or tracer.
        ValueError: If ``count`` is less than ``1``.
    """
    n_layers = validate_positive_int(count, "count")

    @nnx.split_rngs(splits=n_layers)
    @nnx.vmap(axis_size=n_layers)
    def _build(layer_rngs: nnx.Rngs) -> LayerT:
        return factory(layer_rngs)

    return _build(rngs)


def _validate_scan_nnx_args(length: int | None, static_args: object, remat: object) -> None:
    """Validate static configuration arguments to :func:`scan_nnx_stack`."""
    if length is not None:
        validate_positive_int(length, "length")
    if not isinstance(static_args, tuple):
        raise TypeError(f"static_args must be a tuple, got {type(static_args).__name__}")
    if remat is not None and not isinstance(remat, RematConfig):
        raise TypeError(f"remat must be a RematConfig or None, got {type(remat).__name__}")


def scan_nnx_stack[LayerT: nnx.Module, CarryT, StepXT, ConstT, OutT](  # noqa: DOC502  # raised by _validate_scan_nnx_args
    layers: LayerT,
    init_carry: CarryT,
    step_fn: Callable[[LayerT, CarryT, StepXT, ConstT, tuple[Hashable, ...]], tuple[CarryT, OutT]],
    *,
    xs: StepXT = None,  # type: ignore[assignment]
    const_args: ConstT = None,  # type: ignore[assignment]
    static_args: tuple[Hashable, ...] = (),
    length: int | None = None,
    remat: RematConfig | None = None,
) -> tuple[CarryT, OutT]:
    """Scan a vectorized homogeneous Flax NNX layer stack via a cached ``jax.lax.scan``.

    Splits ``layers`` via :func:`flax.nnx.split` and delegates to a module-level
    ``jax.jit``-cached scan that reconstructs each layer with ``nnx.merge(..., copy=True)``.
    Repeated calls with updated parameter values, new stack instances of identical structure,
    or ``nnx.view`` mode switches reuse cached executables cleanly and compose with
    ``jax.jit``, ``jax.grad``, ``nnx.grad``, ``jax.jacfwd``, ``jax.vmap``, and Flax NNX
    Tree Mode (``graph=False``).

    Each reconstructed layer is treated as read-only: any per-step state updates must flow
    explicitly through ``carry``. Prefer :func:`scan_nnx_stack` over :func:`flax.nnx.scan`
    for read-only layer stacks that benefit from zero-recompilation caching across weight
    updates and distinct stack instances, :class:`~substrax.control_flow.RematConfig`
    carry-checkpoint tagging, and identical Graph Mode / Tree Mode execution; use
    :func:`flax.nnx.scan` directly when in-place ``nnx.Variable`` mutations inside the scan
    body must propagate back to ``layers``.

    Args:
        layers: Vectorized homogeneous NNX module whose state leaves carry a leading layer
            axis (as returned by :func:`create_nnx_stack`), or a stateless module when
            ``length`` is supplied explicitly.
        init_carry: Initial carry PyTree passed into the first scanned layer.
        step_fn: Module-level pure callable
            ``(block, carry, step_x, const_args, static_args) -> (next_carry, y)`` executed
            for each layer. Pass a module-level function (not a per-call closure) so
            ``jax.jit`` reuses one compiled program across calls. Return ``(next_carry, None)``
            when no per-layer outputs are needed.
        xs: Optional per-layer auxiliary input PyTree with leading axis matching the layer
            count, or ``None``.
        const_args: Optional traced dynamic PyTree broadcast across all layers (for example
            masks or conditioning tensors).
        static_args: Tuple of static hashable options forwarded to ``step_fn``.
        length: Optional explicit scan length (required when both ``layers`` state and ``xs``
            contain no array leaves).
        remat: Optional :class:`~substrax.control_flow.RematConfig` wrapping each scanned
            layer with ``jax.checkpoint`` and optional carry ``checkpoint_name`` tagging.
            When using closure-returning ``jax.checkpoint_policies``, reuse a constant
            ``RematConfig`` instance across calls so ``jax.jit`` reuses one compiled program.

    Returns:
        Tuple ``(final_carry, ys)`` where ``ys`` stacks the per-layer outputs (or ``None``
        when ``step_fn`` returns ``None`` as its second element).

    Raises:
        ValueError: If ``length`` is non-positive.
        TypeError: If ``static_args`` is not a ``tuple`` or ``remat`` is neither
            :class:`~substrax.control_flow.RematConfig` nor ``None``.
    """
    _validate_scan_nnx_args(length, static_args, remat)
    graphdef, state = nnx.split(layers)
    spec = _ScanSpec(step_fn=step_fn, static_args=static_args, length=length, remat=remat)
    return _run_scanned_nnx_stack(spec, graphdef, state, init_carry, xs, const_args)


__all__ = [
    "create_nnx_stack",
    "scan_nnx_stack",
]
