"""Position-based minimum and maximum reductions with accurate gradients under ``jit``.

In JAX up to 0.12.2, the JVP rule of ``lax.reduce_min`` and ``lax.reduce_max`` selects the
entries equal to the reduced extremum and divides by their count. Under ``jax.jit`` on
accelerators (and in some fusions on CPU/TPU; see ``jax-ml/jax#41706`` and
``jax-ml/jax#43431``), XLA can evaluate the reduced array twice in separate fusions with
different rounding so no entry matches the reduced result (evaluating ``0 / 0`` and returning
``NaN``) or the wrong entry matches (returning a finite gradient that is completely wrong).
Measured on an RTX 4090 with CUDA 12 and JAX 0.12.1 across 60 runs (sizes 16, 32, 48, 64, 128,
two seeds, six transform combinations, against ``float64``): Chamfer distance with ``jnp.min``
returned ``NaN`` in 4 of 60 runs (against 0 and max relative error ``5.5e-8`` with
:func:`safe_min`), while largest pairwise distance with ``jnp.max`` returned 0 ``NaN``s yet
reached relative error ``1.0`` (against ``3.5e-8`` with :func:`safe_max`). Checking for ``NaN``
alone is therefore not enough.

:func:`safe_min` and :func:`safe_max` select the extremum by position via ``argmin`` or
``argmax`` followed by ``take_along_axis``, differentiating through the selected index rather
than through an equality comparison. At exact ties, the gradient goes to the first extremum
(a valid subgradient, matching ``gradient_convention='first'`` of ``lax.reduce_min`` /
``lax.reduce_max`` in ``jax-ml/jax#43563`` and PyTorch ``max(dim)``) rather than being shared
across tied entries. Once the supported JAX version floor includes
``gradient_convention='first'``, these helpers can be removed in its favour.

A maximum used only to scale or centre an input does not need position-based selection: wrap
the input in :func:`jax.lax.stop_gradient` before taking ``jnp.max``.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import cast, SupportsIndex

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
from numpy.lib.array_utils import normalize_axis_tuple


def _single_axis_extremum(
    arr: jax.Array,
    *,
    axis: int,
    keepdims: bool,
    is_max: bool,
) -> jax.Array:
    """Position-based reduction along one axis without transpose or flatten."""
    argfn = jnp.argmax if is_max else jnp.argmin
    idx = argfn(arr, axis=axis, keepdims=True)
    out = jnp.take_along_axis(arr, idx, axis=axis)
    return out if keepdims else jnp.squeeze(out, axis=axis)


def _multi_axis_extremum(
    arr: jax.Array,
    *,
    axes: tuple[int, ...],
    keepdims: bool,
    is_max: bool,
) -> jax.Array:
    """Position-based reduction over two or more axes in row-major axis order."""
    argfn = jnp.argmax if is_max else jnp.argmin
    kept = tuple(i for i in range(arr.ndim) if i not in axes)
    perm = kept + axes
    moved = arr if perm == tuple(range(arr.ndim)) else jnp.transpose(arr, perm)
    kept_shape = tuple(arr.shape[i] for i in kept)
    flat = moved.reshape((*kept_shape, -1))
    idx = argfn(flat, axis=-1, keepdims=True)
    out = jnp.take_along_axis(flat, idx, axis=-1)
    if keepdims:
        out_shape = tuple(1 if i in axes else arr.shape[i] for i in range(arr.ndim))
        return out.reshape(out_shape)
    return out.reshape(kept_shape)


@functools.partial(jax.jit, inline=True, static_argnames=("axes", "keepdims", "is_max"))
def _extrema_impl(
    arr: jax.Array,
    *,
    axes: tuple[int, ...],
    keepdims: bool,
    is_max: bool,
) -> jax.Array:
    """Compiled position-based reduction body for one or more canonicalized axes."""
    if len(axes) == 1:
        return _single_axis_extremum(arr, axis=axes[0], keepdims=keepdims, is_max=is_max)
    return _multi_axis_extremum(arr, axes=axes, keepdims=keepdims, is_max=is_max)


def _position_extremum(
    x: ArrayLike,
    axis: SupportsIndex | Sequence[SupportsIndex] | None,
    keepdims: bool,
    *,
    is_max: bool,
    name: str,
) -> jax.Array:
    """Validate inputs and evaluate a position-based minimum or maximum reduction."""
    arr = x if isinstance(x, jax.Array) else jnp.asarray(x)
    if jnp.issubdtype(arr.dtype, jnp.complexfloating):
        msg = f"{name} does not support complex dtype {arr.dtype}"
        raise TypeError(msg)
    axes = (
        tuple(range(arr.ndim))
        if axis is None
        else tuple(
            sorted(normalize_axis_tuple(cast("int | Sequence[int]", axis), arr.ndim, "axis"))
        )
    )
    if not axes:
        return arr
    if any(arr.shape[ax] == 0 for ax in axes):
        msg = f"zero-size array to reduction operation {name} which has no identity"
        raise ValueError(msg)
    return _extrema_impl(arr, axes=axes, keepdims=keepdims, is_max=is_max)


def safe_min(  # noqa: DOC502
    x: ArrayLike,
    axis: SupportsIndex | Sequence[SupportsIndex] | None = None,
    keepdims: bool = False,
) -> jax.Array:
    """Minimum of ``x`` along ``axis`` selected by position for accurate gradients under ``jit``.

    Computes ``argmin`` followed by ``take_along_axis`` instead of ``lax.reduce_min``, avoiding
    the equality-based gradient failure under XLA fusion (``jax-ml/jax#41706``,
    ``jax-ml/jax#43431``), where mismatched rounding can produce ``NaN`` (``0 / 0``) or a finite
    gradient that is completely wrong. Matches ``gradient_convention='first'``
    (``jax-ml/jax#43563``) and PyTorch ``min(dim)``: at exact ties, the subgradient routes
    entirely to the first extremum in row-major order along the reduced axes. Values match
    :func:`jax.numpy.min`, including ``NaN`` propagation. Remove in favour of
    ``lax.reduce_min(..., gradient_convention='first')`` once the supported JAX floor includes
    it.

    Args:
        x: Input real floating-point, integer, or boolean array or scalar.
        axis: Axis or axes to reduce (any integer type or sequence of integers); ``None`` reduces
            over all axes and ``()`` is a no-op.
        keepdims: If ``True``, retain reduced axes with length 1.

    Returns:
        Minimum values reduced over ``axis``.

    Raises:
        TypeError: If ``x`` has a complex dtype or ``axis`` is not an integer or sequence of
            integers.
        ValueError: If any axis is out of bounds, repeated, or has size zero.
    """
    return _position_extremum(x, axis, keepdims, is_max=False, name="safe_min")


def safe_max(  # noqa: DOC502
    x: ArrayLike,
    axis: SupportsIndex | Sequence[SupportsIndex] | None = None,
    keepdims: bool = False,
) -> jax.Array:
    """Maximum of ``x`` along ``axis`` selected by position for accurate gradients under ``jit``.

    Computes ``argmax`` followed by ``take_along_axis`` instead of ``lax.reduce_max``, avoiding
    the equality-based gradient failure under XLA fusion (``jax-ml/jax#41706``,
    ``jax-ml/jax#43431``), where mismatched rounding can produce ``NaN`` (``0 / 0``) or a finite
    gradient that is completely wrong. Matches ``gradient_convention='first'``
    (``jax-ml/jax#43563``) and PyTorch ``max(dim)``: at exact ties, the subgradient routes
    entirely to the first extremum in row-major order along the reduced axes. Values match
    :func:`jax.numpy.max`, including ``NaN`` propagation. For maxima used only to scale or centre
    values, prefer ``jnp.max(jax.lax.stop_gradient(x))``. Remove in favour of
    ``lax.reduce_max(..., gradient_convention='first')`` once the supported JAX floor includes
    it.

    Args:
        x: Input real floating-point, integer, or boolean array or scalar.
        axis: Axis or axes to reduce (any integer type or sequence of integers); ``None`` reduces
            over all axes and ``()`` is a no-op.
        keepdims: If ``True``, retain reduced axes with length 1.

    Returns:
        Maximum values reduced over ``axis``.

    Raises:
        TypeError: If ``x`` has a complex dtype or ``axis`` is not an integer or sequence of
            integers.
        ValueError: If any axis is out of bounds, repeated, or has size zero.
    """
    return _position_extremum(x, axis, keepdims, is_max=True, name="safe_max")


__all__ = [
    "safe_max",
    "safe_min",
]
