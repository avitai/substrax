"""Strict-promotion-safe dtype helpers and masked non-finite sanitization for JAX.

All primitives in this module depend strictly on JAX and compose cleanly under
``jax.numpy_dtype_promotion("strict")``, ``jax.debug_nans(True)``, ``jax.jit``,
``jax.vmap``, and forward- and reverse-mode autodiff.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike, DTypeLike


def promote_dtypes(*values: ArrayLike | DTypeLike) -> jnp.dtype:
    """Resolve the jointly promoted JAX dtype safely under ``strict`` dtype promotion.

    Args:
        *values: One or more arrays, Python scalars, or dtype-like objects to promote jointly.

    Returns:
        Canonical promoted JAX dtype under JAX's standard promotion lattice.

    Raises:
        ValueError: If called with no arguments.
    """
    if not values:
        raise ValueError("promote_dtypes requires at least one value or dtype")
    with jax.numpy_dtype_promotion("standard"):
        return jnp.result_type(*values)


def _resolve_target_dtype(
    present: list[jax.Array],
    *,
    dtype: DTypeLike | None,
    inexact: bool,
) -> jnp.dtype:
    """Resolve and validate the target dtype for :func:`promote_dtype`."""
    if dtype is not None:
        target = jnp.dtype(dtype)
        if inexact and not jnp.issubdtype(target, jnp.inexact):
            raise ValueError(f"Dtype must be inexact: {target}")
        return target
    target = promote_dtypes(*present)
    if inexact and not jnp.issubdtype(target, jnp.inexact):
        target = promote_dtypes(jnp.float32, target)
    return target


def _to_optional_array(arg: ArrayLike | None) -> jax.Array | None:
    """Convert a non-``None`` argument to a JAX array without copying existing arrays."""
    if arg is None:
        return None
    return arg if isinstance(arg, jax.Array) else jnp.asarray(arg)


def _cast_optional(arr: jax.Array | None, target: jnp.dtype) -> jax.Array | None:
    """Cast a non-``None`` JAX array to strong ``target`` without copying matching strong arrays."""
    if arr is None or (arr.dtype == target and not arr.weak_type):
        return arr
    return arr.astype(target)


def promote_dtype[T: tuple[Any, ...]](  # noqa: DOC502  # ValueError raised via _resolve_target_dtype
    args: T,
    /,
    *,
    dtype: DTypeLike | None = None,
    inexact: bool = True,
) -> T:
    """Promote a tuple of array-like inputs to a common dtype safely under ``strict`` promotion.

    Drop-in replacement for ``flax.nnx.nn.dtypes.promote_dtype`` satisfying the
    ``PromoteDtypeFn`` callable contract ``(args, /, *, dtype=None, inexact=True) -> args``.
    Passing ``promote_dtype=substrax.math.promote_dtype`` to Flax NNX layers such as
    ``nnx.Linear``, ``nnx.LinearGeneral``, ``nnx.Conv``, or ``nnx.Einsum`` (or
    ``qkv_promote_dtype`` / ``out_promote_dtype`` on ``nnx.MultiHeadAttention``) allows
    mixed-dtype calls (for example ``bfloat16`` or ``float64`` activations with ``float32``
    parameters when ``dtype=None``) to trace cleanly under
    ``jax.numpy_dtype_promotion("strict")``. ``None`` placeholders are preserved in place.

    Args:
        args: Tuple of JAX-array-compatible values or ``None`` placeholders.
        dtype: Optional explicit target dtype override. When ``None``, the common dtype is
            inferred from non-``None`` entries via :func:`promote_dtypes` (and promoted with
            ``float32`` when ``inexact=True`` and the inferred dtype is integral or boolean).
        inexact: When ``True``, require the target dtype to be real or complex floating-point.

    Returns:
        Tuple of the same length with non-``None`` entries converted to JAX arrays of the
        resolved dtype and ``None`` entries left unchanged.

    Raises:
        ValueError: If ``dtype`` is explicitly specified as a non-inexact dtype while
            ``inexact=True``.
    """
    converted = [_to_optional_array(arg) for arg in args]
    present = [arr for arr in converted if arr is not None]
    if dtype is None and not present:
        return args
    target = _resolve_target_dtype(present, dtype=dtype, inexact=inexact)
    return tuple(_cast_optional(arr, target) for arr in converted)  # type: ignore[return-value]


def _resolve_min_float_dtype(min_dtype: object) -> jnp.dtype:
    """Validate and canonicalize ``min_dtype`` as a real floating-point JAX dtype."""
    if min_dtype is None:
        raise TypeError("min_dtype must be a real floating-point dtype, got None")
    resolved_min = jnp.dtype(jax.dtypes.canonicalize_dtype(min_dtype))
    if not jnp.issubdtype(resolved_min, jnp.floating):
        raise TypeError(f"min_dtype must be a real floating-point dtype, got {resolved_min}")
    return resolved_min


def working_float_dtype(  # noqa: DOC502  # TypeError raised via _resolve_min_float_dtype
    *values: ArrayLike | DTypeLike,
    min_dtype: DTypeLike = jnp.float32,
) -> jnp.dtype:
    """Resolve a working floating-point dtype at least as wide as ``min_dtype``.

    Upcasts narrow floating-point (``bfloat16``, ``float16``), integer, and boolean inputs
    to at least ``min_dtype`` (default ``float32``) via a single associative join
    ``jnp.result_type(*values, resolved_min)``. Unlike two-step promotion, weak Python
    scalars (such as ``1.0`` paired with ``int32`` or ``bool_``) do not spuriously widen to
    ``float64`` when ``jax.enable_x64(True)`` is active, while strong ``float64`` and
    ``complex128`` arrays or dtypes preserve 64-bit precision under ``jax.enable_x64(True)``
    and canonicalize to 32-bit precision when x64 is disabled.

    Args:
        *values: Optional arrays, Python scalars, or dtype-like objects whose dtypes are
            promoted; when omitted, returns the canonicalized ``min_dtype``.
        min_dtype: Minimum real floating-point working dtype (default ``jnp.float32``).

    Returns:
        Promoted floating-point (or complex, if any input is complex) JAX dtype at least as
        wide as ``min_dtype``.

    Raises:
        TypeError: If ``min_dtype`` is ``None`` or is not a real floating-point dtype.
    """
    resolved_min = _resolve_min_float_dtype(min_dtype)
    if not values:
        return resolved_min
    with jax.numpy_dtype_promotion("standard"):
        return jnp.result_type(*values, resolved_min)


def as_bool_mask(mask: ArrayLike) -> jax.Array:
    """Convert a boolean, integer, or real floating-point validity mask to ``jnp.bool_``.

    Safe under ``jax.numpy_dtype_promotion("strict")`` and ``jax.debug_nans(True)``. Treats
    positive values as ``True`` and ``0``, ``-0.0``, negative values, ``-inf``, and ``NaN``
    as ``False`` (avoiding ``jnp.asarray(jnp.nan, dtype=bool) -> True``). Boolean JAX arrays
    pass through unchanged without copying.

    Args:
        mask: Validity mask array where ``True`` or positive entries denote active positions.

    Returns:
        Boolean JAX array matching the shape of ``mask``.

    Raises:
        TypeError: If ``mask`` has a complex dtype.
    """
    arr = mask if isinstance(mask, jax.Array) else jnp.asarray(mask)
    if arr.dtype == jnp.bool_:
        return arr
    if jnp.issubdtype(arr.dtype, jnp.complexfloating):
        raise TypeError(f"as_bool_mask does not accept complex masks, got {arr.dtype}")
    zero = jnp.asarray(0.0 if jnp.issubdtype(arr.dtype, jnp.floating) else 0, dtype=arr.dtype)
    return arr > zero


def sanitize_masked_nonfinite(x: ArrayLike, mask: ArrayLike) -> jax.Array:  # noqa: DOC502  # ValueError raised by jnp.broadcast_to
    """Replace non-finite entries at inactive mask positions with zero, preserving finite ones.

    Blocks ``NaN`` and ``Inf`` values on masked padding from contaminating forward reductions
    or reverse-mode gradients while:

    - leaving finite values at inactive positions untouched (preserving zero-weight influence
      derivatives ``d/dw_i`` and reference parity on finite padded tensors), and
    - leaving non-finite values at active (``True``) positions untouched so genuine domain
      errors are never silently hidden.

    Args:
        x: Input array to sanitize.
        mask: Broadcastable boolean or numeric validity mask (converted via
            :func:`as_bool_mask`, with ``True`` / positive entries denoting active positions).

    Returns:
        JAX array with the same dtype and shape as ``x``, with zero replacing non-finite
        values at inactive mask positions.

    Raises:
        ValueError: If ``mask`` cannot be broadcast to ``x.shape``.
    """
    arr = x if isinstance(x, jax.Array) else jnp.asarray(x)
    keep = jnp.broadcast_to(as_bool_mask(mask), arr.shape)
    if not jnp.issubdtype(arr.dtype, jnp.inexact):
        return arr
    return jnp.where(keep | jnp.isfinite(arr), arr, jnp.zeros((), dtype=arr.dtype))


__all__ = [
    "as_bool_mask",
    "promote_dtype",
    "promote_dtypes",
    "sanitize_masked_nonfinite",
    "working_float_dtype",
]
