"""Autograd-safe elementary mathematical operations for JAX.

Every primitive in this module obeys three invariants:

1. **Degenerate-branch predicates preserve ``NaN`` and domain errors.** Predicates test the
   exact singularity (e.g., ``x == 0.0`` or ``abs(x) == 1.0``) rather than the interior
   (``x > 0.0``), so ``NaN`` and out-of-domain inputs propagate ``NaN`` instead of silently
   collapsing to ``0.0``.
2. **Exact primals with zero additive epsilon bias.** No ``eps`` is added to denominators or
   radicands, preserving full ``float64`` accuracy away from singularities and exact zeros at
   singularities.
3. **Higher-order and Flax NNX tree-mode compatibility.** All operations use pure JAX array
   primitives and ``@jax.custom_jvp`` rules with double-``where`` guards, remaining finite
   through first- and second-order differentiation, ``jax.jit``, ``jax.vmap``, and
   ``nnx.jit(..., graph=False)``.

The rescaled norm family (``scaled_norm``, ``safe_hypot``, ``floor_at``, ``safe_asinh``) is ported
from ``timoklein/hyperbolix`` (``hyperbolix/utils/math_utils.py`` at commit
``96aba0558e0b41e88a98b6670fa28928431720a7``, MIT License, Copyright (c) 2026 Timo Klein and Thomas
Lang) implementing exact radix-2 exponent scaling of Euclidean norms and hypotenuses (Blue 1978,
*ACM Trans. Math. Softw.* 4(1), 15-23; Higham 2002, *Accuracy and Stability of Numerical
Algorithms*, 2nd ed., §27.4); ``pow2_divisor`` extends that radix-2 divisor with ``substrax``'s own
integer bit-space IEEE-754 zero/subnormal/non-finite classification (so eager and compiled XLA CPU
DAZ/FTZ worker pools agree on subnormals) and ``[finfo.tiny, 1 / finfo.tiny]`` top-binade reciprocal
cap. The custom-JVP inverse trigonometric guards (``safe_arccos``, ``safe_arcsin``, ``safe_atan2``)
reference ``jax-md`` (``jax_md/_nn/uma/common/rotation.py``, Apache-2.0) and extend them with
degenerate-branch predicates, difference-of-squares ``(1 - x) * (1 + x)`` endpoint factorization,
and exact power-of-two tangent rescaling.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from substrax.math.dtypes import as_bool_mask, promote_dtypes, working_float_dtype


_SQUARE_ROOT_ORDER = 2.0


def _as_floating(x: ArrayLike) -> jax.Array:
    """Convert ``x`` to a floating-point JAX array, preserving existing float dtypes.

    Args:
        x: Input array or scalar.

    Returns:
        Floating-point JAX array.
    """
    arr = x if isinstance(x, jax.Array) else jnp.asarray(x)
    if jnp.issubdtype(arr.dtype, jnp.floating):
        return arr
    return arr.astype(promote_dtypes(arr, 0.0))


def _as_inexact(x: ArrayLike) -> jax.Array:
    """Convert ``x`` to a real or complex floating-point JAX array under strict promotion."""
    arr = x if isinstance(x, jax.Array) else jnp.asarray(x)
    if jnp.issubdtype(arr.dtype, jnp.inexact):
        return arr
    return arr.astype(promote_dtypes(arr, 0.0))


def _real_or_integer(raw: jax.Array, name: str) -> jax.Array:
    """Validate that ``raw`` has a real floating-point or integer dtype (not bool/complex)."""
    if raw.dtype.kind in {"b", "c"}:
        raise TypeError(f"{name} requires real floating or integer inputs, got {raw.dtype}")
    return raw


@jax.jit(inline=True)
def _safe_sqrt_impl(x: jax.Array) -> jax.Array:
    """Square root of ``x`` with derivative ``0`` at ``+/-0.0`` and ``jnp.sqrt`` elsewhere.

    Args:
        x: Array of radicands.

    Returns:
        ``jnp.sqrt(x)`` with ``+0.0`` and zero derivative at ``+/-0.0``.
    """
    val = _as_floating(x)
    zero = jnp.zeros((), dtype=val.dtype)
    one = jnp.ones((), dtype=val.dtype)
    at_zero = val == zero
    safe = jnp.where(at_zero, one, val)
    return jnp.where(at_zero, zero, jnp.sqrt(safe))


def safe_sqrt(x: ArrayLike) -> jax.Array:
    """Element-wise square root with zero derivative at ``0`` and ``NaN`` preservation.

    Uses the hardware ``jnp.sqrt`` path rather than ``x ** 0.5`` so eager and compiled
    executions agree bit for bit on ``float32`` inputs and ``-inf`` produces ``NaN``.

    Args:
        x: Non-negative radicands.

    Returns:
        ``sqrt(x)`` element-wise; ``+0.0`` with zero derivative at ``+/-0.0``, and ``NaN``
        where ``x`` is ``NaN`` or negative.
    """
    arr = x if isinstance(x, jax.Array) else jnp.asarray(x)
    return _safe_sqrt_impl(arr)


@jax.jit(inline=True)
def _safe_root_general_impl(x: jax.Array, order: ArrayLike) -> jax.Array:
    """Compiled general-order root body with zero derivative at ``+/-0.0``."""
    arr = _as_floating(x)
    zero = jnp.zeros((), dtype=arr.dtype)
    one = jnp.ones((), dtype=arr.dtype)
    order_arr = jnp.asarray(order).astype(arr.dtype)
    at_zero = arr == zero
    safe = jnp.where(at_zero, one, arr)
    return jnp.where(at_zero, zero, safe ** (one / order_arr))


def safe_root(x: ArrayLike, *, order: float | ArrayLike = 2.0) -> jax.Array:
    """The ``order``-th root of non-negative ``x`` with zero derivative at ``0``.

    When ``order`` is a static Python ``2`` or ``2.0``, dispatches to :func:`safe_sqrt` for
    exact hardware-``sqrt`` parity between eager and compiled paths. A traced ``order`` under
    ``jax.jit`` takes the general power path without Python control flow on tracers.

    Args:
        x: Non-negative radicands.
        order: Root order; ``2`` uses ``jnp.sqrt`` when passed as a static Python number.

    Returns:
        ``x ** (1 / order)`` element-wise; ``+0.0`` with zero derivative at ``+/-0.0``, and
        ``NaN`` where ``x`` is ``NaN`` or negative.
    """
    if isinstance(order, (int, float)) and order == _SQUARE_ROOT_ORDER:
        return safe_sqrt(x)
    arr = x if isinstance(x, jax.Array) else jnp.asarray(x)
    return _safe_root_general_impl(arr, order)


@functools.partial(jax.jit, inline=True, static_argnames=("axis", "keepdims"))
def _safe_norm_impl(
    x: jax.Array,
    *,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> jax.Array:
    """Compiled Euclidean norm body with zero gradient at the zero vector."""
    arr = _as_inexact(x)
    if jnp.issubdtype(arr.dtype, jnp.complexfloating):
        sq = jnp.square(jnp.real(arr)) + jnp.square(jnp.imag(arr))
    else:
        sq = jnp.square(arr)
    return _safe_sqrt_impl(jnp.sum(sq, axis=axis, keepdims=keepdims))


def safe_norm(
    x: ArrayLike,
    *,
    axis: int | Sequence[int] | None = None,
    keepdims: bool = False,
) -> jax.Array:
    """Euclidean norm of ``x`` over ``axis`` with zero gradient at the zero vector.

    Compiles to a single ``sqrt`` in both forward and backward passes and preserves ``NaN``.
    For inputs whose squares can overflow or underflow ``float32`` (``|x| > 1.8e19`` or
    ``|x| < 1e-19``), use :func:`scaled_norm`.

    Args:
        x: Input array.
        axis: Axis or axes to reduce; ``None`` reduces all elements.
        keepdims: If ``True``, retain reduced axes with length 1.

    Returns:
        Euclidean norm reduced over ``axis``.
    """
    arr = x if isinstance(x, jax.Array) else jnp.asarray(x)
    axis_key = axis if axis is None or isinstance(axis, int) else tuple(axis)
    return _safe_norm_impl(arr, axis=axis_key, keepdims=keepdims)


@jax.jit(inline=True)
def _pow2_divisor_impl(raw: jax.Array) -> jax.Array:
    """Compiled integer bit-space radix-2 divisor body."""
    val = jax.lax.stop_gradient(_as_floating(_real_or_integer(raw, "pow2_divisor")))
    width = 8 * val.dtype.itemsize
    nmant = jnp.finfo(val.dtype).nmant
    exp_bits = width - 1 - nmant
    uint_dtype = jnp.dtype(f"uint{width}")
    abs_mask = jnp.asarray((1 << (width - 1)) - 1, dtype=uint_dtype)
    exp_mask = jnp.asarray(((1 << exp_bits) - 1) << nmant, dtype=uint_dtype)
    tiny_bits = jnp.asarray(1 << nmant, dtype=uint_dtype)
    max_div_bits = jnp.asarray(((1 << exp_bits) - 3) << nmant, dtype=uint_dtype)
    one_bits = jax.lax.bitcast_convert_type(jnp.ones((), dtype=val.dtype), uint_dtype)

    abs_bits = jax.lax.bitcast_convert_type(val, uint_dtype) & abs_mask
    is_finite_nonzero = (abs_bits > 0) & (abs_bits < exp_mask)
    pow2_bits = jnp.clip(abs_bits & exp_mask, tiny_bits, max_div_bits)
    out_bits = jnp.where(is_finite_nonzero, pow2_bits, one_bits)
    return jax.lax.bitcast_convert_type(out_bits, val.dtype)


def pow2_divisor(x: ArrayLike) -> jax.Array:  # noqa: DOC502
    """Return ``clip(2**floor(log2(|x|)), finfo.tiny, 1 / finfo.tiny)`` as a power-of-two divisor.

    Dividing and multiplying by an exact normal power of two shifts only the IEEE-754 exponent,
    adding zero mantissa rounding error on normal floating-point inputs while preventing
    intermediate square or pairwise-sum overflow and underflow (Blue 1978; Higham 2002, §27.4):

    * Takes absolute magnitude in unsigned integer bit space and wraps the input in
      :func:`jax.lax.stop_gradient` so no derivative traces through integer bitcasts.
    * Classifies zero, subnormal, and non-finite bit patterns directly in integer space rather than
      through floating-point comparisons or ``ldexp``, preventing XLA CPU DAZ/FTZ worker pools from
      diverging between eager and ``jax.jit`` execution on subnormal inputs.
    * Maps zero and non-finite magnitudes to ``1.0``, floors subnormals at ``finfo(dtype).tiny``
      (preserving finite division without overflow; note that on backends with flush-to-zero /
      denormals-are-zero enabled, such as XLA CPU, floating-point division of a subnormal input
      flushes ``x / pow2_divisor(x)`` to ``0.0``, whereas exact round-trip without underflow holds
      on normal inputs ``|x| >= finfo(dtype).tiny``), and caps the top binade
      ``[2**max_exp, finfo.max]`` at ``1 / finfo(dtype).tiny`` (``2**(max_exp - 1)``) so both
      ``d`` and its reciprocal ``1 / d`` remain normal IEEE-754 numbers whether a caller evaluates
      ``x / d`` or ``x * (1 / d)`` (or XLA rewrites broadcast division ``x / d[..., None]``).

    Args:
        x: Real floating-point or integer array or scalar of magnitudes (integers are promoted to
            default floating-point precision).

    Returns:
        Positive normal power-of-two array with normal reciprocal, ``stop_gradient``, and the
        floating dtype and shape of ``x``.

    Raises:
        TypeError: If ``x`` has a complex or boolean dtype.
    """
    raw = x if isinstance(x, jax.Array) else jnp.asarray(x)
    return _pow2_divisor_impl(raw)


@functools.partial(jax.jit, inline=True, static_argnames=("axis", "keepdims"))
def _scaled_norm_pair_impl(
    x: jax.Array,
    *,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Compiled rescaled Euclidean norm pair ``(divisor, scaled)`` with zero grad at 0."""
    values = _as_inexact(x)
    if jnp.issubdtype(values.dtype, jnp.complexfloating):
        re = jnp.real(values)
        im = jnp.imag(values)
        scale = jax.lax.stop_gradient(
            jnp.max(jnp.maximum(jnp.abs(re), jnp.abs(im)), axis=axis, keepdims=True)
        )
        divisor = _pow2_divisor_impl(scale)
        squares = jnp.sum(
            jnp.square(re / divisor) + jnp.square(im / divisor),
            axis=axis,
            keepdims=keepdims,
        )
    else:
        scale = jax.lax.stop_gradient(jnp.max(jnp.abs(values), axis=axis, keepdims=True))
        divisor = _pow2_divisor_impl(scale)
        squares = jnp.sum(jnp.square(values / divisor), axis=axis, keepdims=keepdims)
    zero = jnp.zeros((), dtype=scale.dtype)
    if keepdims:
        divisor_out = divisor
        is_zero = scale == zero
    elif axis is not None:
        divisor_out = jnp.squeeze(divisor, axis=axis)
        is_zero = jnp.squeeze(scale, axis=axis) == zero
    else:
        divisor_out = divisor.reshape(())
        is_zero = scale.reshape(()) == zero
    squares_safe = jnp.where(is_zero, jnp.ones_like(squares), squares)
    scaled = jnp.where(is_zero, jnp.zeros_like(squares), jnp.sqrt(squares_safe))
    return divisor_out, scaled


@functools.partial(jax.jit, inline=True, static_argnames=("axis", "keepdims"))
def _scaled_norm_impl(
    x: jax.Array,
    *,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> jax.Array:
    """Compiled rescaled Euclidean norm body with zero gradient at the zero vector."""
    divisor, scaled = _scaled_norm_pair_impl(x, axis=axis, keepdims=keepdims)
    return divisor * scaled


def _norm_ratio_from_pairs(
    d_x: jax.Array,
    n_x: jax.Array,
    d_y: jax.Array,
    n_y: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Combine ``scaled_norm_pair`` outputs into ``(ratio, exp_y)`` via integer exponents."""
    q_n = safe_divide(n_x, n_y, fill_value=jnp.nan)
    _, exp_x = _frexp_core(d_x)
    _, exp_y = _frexp_core(d_y)
    delta_exp = jax.lax.stop_gradient(exp_x - exp_y)
    return jnp.ldexp(q_n, delta_exp), exp_y


def _scaled_inner_product(
    v: jax.Array,
    d: jax.Array,
    dv: jax.Array,
    lo: jax.Array,
    *,
    axis: int | tuple[int, ...] | None,
    keepdims: bool,
) -> jax.Array:
    """Evaluate ``sum(Re(conj(v / d) * (dv * lo)))`` along ``axis`` under strict promotion."""
    if jnp.issubdtype(v.dtype, jnp.complexfloating):
        prod = (jnp.real(v) / d) * (jnp.real(dv) * lo) + (jnp.imag(v) / d) * (jnp.imag(dv) * lo)
    else:
        prod = (v / d) * (dv * lo)
    return jnp.sum(prod, axis=axis, keepdims=keepdims)


@functools.partial(jax.custom_jvp, nondiff_argnums=(2, 3))
def _scaled_norm_ratio_core(
    x: jax.Array,
    y: jax.Array,
    axis: int | tuple[int, ...] | None,
    keepdims: bool,
) -> jax.Array:
    """Core overflow-safe norm ratio in working precision with analytic ``custom_jvp``."""
    d_x, n_x = _scaled_norm_pair_impl(x, axis=axis, keepdims=keepdims)
    d_y, n_y = _scaled_norm_pair_impl(y, axis=axis, keepdims=keepdims)
    ratio, _ = _norm_ratio_from_pairs(d_x, n_x, d_y, n_y)
    return ratio


def _format_reduced(
    arr: jax.Array,
    axis: int | tuple[int, ...] | None,
    keepdims: bool,
    out_ndim: int,
) -> jax.Array:
    """Apply ``keepdims`` semantics to an intermediate ratio or tangent array."""
    if axis is not None:
        return arr if keepdims else jnp.squeeze(arr, axis=axis)
    return arr.reshape((1,) * out_ndim) if keepdims else arr


def _scaled_norm_ratio_jvp(
    axis: int | tuple[int, ...] | None,
    keepdims: bool,
    primals: tuple[jax.Array, jax.Array],
    tangents: tuple[jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """Analytic JVP ``<x, dx> / (||x|| ||y||) - ratio * <y, dy> / ||y||**2`` without ``exp_x``."""
    x, y = primals
    dx, dy = tangents
    kd = axis is not None
    d_x, n_x = _scaled_norm_pair_impl(x, axis=axis, keepdims=kd)
    d_y, n_y = _scaled_norm_pair_impl(y, axis=axis, keepdims=kd)
    ratio_kd, exp_y = _norm_ratio_from_pairs(d_x, n_x, d_y, n_y)

    zero = jnp.zeros((), dtype=n_y.dtype)
    one = jnp.ones((), dtype=n_y.dtype)
    is_zero_x = n_x == zero
    is_zero_y = n_y == zero
    safe_x = jnp.where(is_zero_x, one, n_x)
    safe_y = jnp.where(is_zero_y, one, n_y)

    # d_y == 2**(exp_y - 1) == 2**(-shift); split shift into two normal powers of two.
    shift = jax.lax.stop_gradient(jnp.int32(1) - exp_y)
    half = shift // jnp.int32(2)
    lo = jnp.ldexp(jnp.ones_like(d_y), half)
    hi = jnp.ldexp(jnp.ones_like(d_y), shift - half)

    # Keep / n after the sum so XLA does not merge d * n into an overflowing single divisor.
    x_inner = _scaled_inner_product(x, d_x, dx, lo, axis=axis, keepdims=kd)
    y_inner = _scaled_inner_product(y, d_y, dy, lo, axis=axis, keepdims=kd)
    x_term = jnp.where(is_zero_x, zero, x_inner / safe_x / safe_y * hi)
    y_term = y_inner / safe_y / safe_y * hi
    coef = jnp.where(is_zero_y, zero, ratio_kd)
    tangent_kd = jnp.where(is_zero_y, zero, x_term - coef * y_term)

    out_ndim = max(x.ndim, y.ndim)
    return (
        _format_reduced(ratio_kd, axis, keepdims, out_ndim),
        _format_reduced(tangent_kd, axis, keepdims, out_ndim),
    )


_scaled_norm_ratio_core.defjvp(_scaled_norm_ratio_jvp)


@functools.partial(jax.jit, inline=True, static_argnames=("axis", "keepdims"))
def _scaled_norm_ratio_impl(
    x: jax.Array,
    y: jax.Array,
    *,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> jax.Array:
    """Compiled overflow-safe Euclidean norm ratio ``||x|| / ||y||`` with NaN at ``||y|| = 0``."""
    x_in = _as_inexact(x)
    y_in = _as_inexact(y)
    out_dtype = jnp.finfo(promote_dtypes(x_in, y_in)).dtype
    work_dtype = working_float_dtype(x_in, y_in)
    x_work = x_in if x_in.dtype == work_dtype else x_in.astype(work_dtype)
    y_work = y_in if y_in.dtype == work_dtype else y_in.astype(work_dtype)
    ratio = _scaled_norm_ratio_core(x_work, y_work, axis, keepdims)
    return ratio if ratio.dtype == out_dtype else ratio.astype(out_dtype)


@jax.custom_jvp
def _frexp_core(val: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Subnormal-exact IEEE-754 ``frexp`` in unsigned integer bit space."""
    width = 8 * val.dtype.itemsize
    nmant = jnp.finfo(val.dtype).nmant
    exp_bits = width - 1 - nmant
    bias = (1 << (exp_bits - 1)) - 1
    uint_dtype = jnp.dtype(f"uint{width}")

    u = jax.lax.bitcast_convert_type(val, uint_dtype)
    sign_mask = jnp.asarray(1 << (width - 1), dtype=uint_dtype)
    exp_max = jnp.asarray((1 << exp_bits) - 1, dtype=uint_dtype)
    mant_mask = jnp.asarray((1 << nmant) - 1, dtype=uint_dtype)
    nmant_u = jnp.asarray(nmant, dtype=uint_dtype)
    half_exp_bits = jnp.asarray((bias - 1) << nmant, dtype=uint_dtype)

    sign = u & sign_mask
    raw_exp = (u >> nmant_u) & exp_max
    raw_mant = u & mant_mask

    zero_u = jnp.asarray(0, dtype=uint_dtype)
    is_exp_zero = raw_exp == zero_u
    is_mant_zero = raw_mant == zero_u
    is_zero = is_exp_zero & is_mant_zero
    is_subnormal = is_exp_zero & (~is_mant_zero)
    is_special = raw_exp == exp_max

    norm_mant_bits = sign | half_exp_bits | raw_mant
    norm_exp = raw_exp.astype(jnp.int32) - jnp.int32(bias - 1)

    # Normalize subnormals in integer bit space via clz so FTZ/DAZ backends keep exact bits
    # (Julia Base frexp; PyTorch Inductor Triton frexp; IEEE-754 logB).
    lz = jax.lax.clz(raw_mant)
    sub_shift = jnp.where(is_subnormal, lz - jnp.asarray(exp_bits, dtype=uint_dtype), zero_u)
    sub_mant_field = (raw_mant << sub_shift) & mant_mask
    sub_mant_bits = sign | half_exp_bits | sub_mant_field
    sub_exp = jnp.int32(2 - bias) - sub_shift.astype(jnp.int32)

    mant_bits = jnp.where(
        is_special,
        u,
        jnp.where(is_zero, sign, jnp.where(is_subnormal, sub_mant_bits, norm_mant_bits)),
    )
    zero_e = jnp.zeros(val.shape, dtype=jnp.int32)
    exp_out = jnp.where(is_special | is_zero, zero_e, jnp.where(is_subnormal, sub_exp, norm_exp))
    return jax.lax.bitcast_convert_type(mant_bits, val.dtype), exp_out


def _frexp_jvp(
    primals: tuple[jax.Array],
    tangents: tuple[jax.Array],
) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    """Differentiate ``frexp`` matching ``jax.numpy.frexp`` (zero integer-exponent tangent)."""
    (val,) = primals
    (val_dot,) = tangents
    mant, exp = _frexp_core(val)
    # Split shift in two halves so subnormal -exp > maxexp never overflows intermediate 2**(-exp).
    neg_exp = -exp
    half_shift = neg_exp // jnp.int32(2)
    mant_dot = jnp.ldexp(jnp.ldexp(val_dot, half_shift), neg_exp - half_shift)
    exp_dot = jnp.zeros(exp.shape, dtype=jax.dtypes.float0)
    return (mant, exp), (mant_dot, exp_dot)


_frexp_core.defjvp(_frexp_jvp)


@jax.jit(inline=True)
def _frexp_impl(raw: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Compiled wrapper around :func:`_frexp_core` for single-dispatch eager execution."""
    return _frexp_core(_as_floating(_real_or_integer(raw, "frexp")))


def frexp(x: ArrayLike) -> tuple[jax.Array, jax.Array]:  # noqa: DOC502
    """Decompose ``x`` into ``(mantissa, exponent)`` with exact subnormal handling on every backend.

    Unlike :func:`jax.numpy.frexp`, which flushes subnormal inputs to signed zero before
    extracting the exponent, this implementation normalizes subnormal bit patterns in unsigned
    integer space via ``bitcast_convert_type`` and ``jax.lax.clz`` (IEEE-754 ``logB`` / Julia
    Base ``frexp`` / Triton ``frexp``), matching :func:`numpy.frexp` bit-for-bit on all finite
    values (including subnormals and signed zeros) and infinities across ``float16``,
    ``bfloat16``, ``float32``, and ``float64`` under eager execution, ``jax.jit``, ``jax.vmap``,
    and forward/reverse differentiation. Any ``NaN`` input (including a signalling ``NaN`` such as
    ``0x7ff0000000000123``) is returned unchanged in bit space with exponent ``0`` (whereas
    :func:`numpy.frexp` quiets signalling ``NaN`` bit patterns).

    Args:
        x: Real floating-point or integer array or scalar (integers promote to canonical float).

    Returns:
        Tuple ``(mantissa, exponent)`` where ``mantissa`` matches ``x``'s floating dtype with
        ``|mantissa|`` in ``[0.5, 1.0)`` for finite non-zero values, and ``exponent`` is ``int32``
        with ``x == mantissa * 2**exponent``.

    Raises:
        TypeError: If ``x`` has a complex or boolean dtype.
    """
    raw = x if isinstance(x, jax.Array) else jnp.asarray(x)
    return _frexp_impl(raw)


def scaled_norm_pair(
    x: ArrayLike,
    *,
    axis: int | Sequence[int] | None = None,
    keepdims: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Return the exact power-of-two divisor and rescaled Euclidean norm ``(divisor, scaled)``.

    Follows LAPACK ``xLASSQ`` (Anderson 2017, *Algorithm 978: Safe Scaling in the Level 1 BLAS*,
    ACM TOMS 44(1), doi:10.1145/3061665; after Blue 1978, *ACM Trans. Math. Softw.* 4(1), 15-23)
    by keeping the radix-2 scale factor separate from the norm of ``x / divisor``. Both parts stay
    finite even when the product ``divisor * scaled == scaled_norm(x)`` would overflow the floating
    maximum, allowing callers to form norm ratios (combining exponents via :func:`frexp` and
    :func:`jax.numpy.ldexp`) or unit directions without premature overflow. Note that in JAX
    ``0.12.1``, :func:`jax.numpy.ldexp` flushes subnormal inputs and underflowing outputs to signed
    zero, so a composed ratio strictly below ``finfo(dtype).tiny`` (about ``1.18e-38`` in
    ``float32``) returns ``0.0`` (absolute error at most ``finfo(dtype).tiny``, relative error
    ``1``).

    ``divisor`` is wrapped in :func:`jax.lax.stop_gradient` and maps zero or non-finite inputs to
    ``1.0``. ``scaled`` is ``0.0`` with exact ``0.0`` first and second derivatives at the zero
    vector and compiles to a single ``sqrt`` instruction in forward and backward passes.

    Args:
        x: Input array (real, complex, or integer).
        axis: Axis or axes to reduce; ``None`` reduces all elements.
        keepdims: If ``True``, retain reduced axes with length 1.

    Returns:
        Tuple ``(divisor, scaled)`` of real floating arrays such that
        ``divisor * scaled == scaled_norm(x, axis=axis, keepdims=keepdims)``.
    """
    arr = x if isinstance(x, jax.Array) else jnp.asarray(x)
    axis_key = axis if axis is None or isinstance(axis, int) else tuple(axis)
    return _scaled_norm_pair_impl(arr, axis=axis_key, keepdims=keepdims)


def scaled_norm(
    x: ArrayLike,
    *,
    axis: int | Sequence[int] | None = None,
    keepdims: bool = False,
) -> jax.Array:
    """Overflow- and underflow-free Euclidean norm with zero gradient at the zero vector.

    Computes ``divisor * scaled`` from :func:`scaled_norm_pair`, rescaling ``x`` by the exact
    power of two just below ``max(abs(x))`` before squaring so norms at ``1e30`` or ``1e-30``
    remain exact in ``float32`` without intermediate overflow or underflow, with a single ``sqrt``
    instruction and exact ``x / ||x||`` gradients. Callers combining two norms into a ratio when
    either individual norm may exceed ``finfo.max`` should call :func:`scaled_norm_ratio` or
    :func:`scaled_norm_pair`.

    Args:
        x: Input array.
        axis: Axis or axes to reduce; ``None`` reduces all elements.
        keepdims: If ``True``, retain reduced axes with length 1.

    Returns:
        Rescaled Euclidean norm reduced over ``axis``.
    """
    arr = x if isinstance(x, jax.Array) else jnp.asarray(x)
    axis_key = axis if axis is None or isinstance(axis, int) else tuple(axis)
    return _scaled_norm_impl(arr, axis=axis_key, keepdims=keepdims)


def scaled_norm_ratio(
    x: ArrayLike,
    y: ArrayLike,
    *,
    axis: int | Sequence[int] | None = None,
    keepdims: bool = False,
) -> jax.Array:
    """Overflow- and underflow-free Euclidean norm ratio ``||x||_2 / ||y||_2``.

    Composes :func:`scaled_norm_pair` on ``x`` and ``y`` (LAPACK ``xLASSQ``, Anderson 2017,
    doi:10.1145/3061665) by dividing the rescaled norms through :func:`safe_divide` (with
    ``fill_value=jnp.nan``) and combining the two power-of-two divisors in integer exponent space
    via :func:`frexp` and :func:`jax.numpy.ldexp`. Narrow inputs (``float16`` and ``bfloat16``)
    are evaluated in :func:`working_float_dtype` (at least ``float32``) and cast back to the
    promoted input dtype, and an analytic ``custom_jvp`` evaluates derivatives from the two pairs
    using only ``d_y``'s exponent so gradients remain finite across wide scale separations even
    when ``||x||_2``, ``||y||_2``, or ``d_x / d_y`` individually overflow or underflow.

    When ``||y||_2 == 0``, returns ``NaN`` with exact ``0.0`` gradients in both arguments. Note
    that in JAX ``0.12.1``, :func:`jax.numpy.ldexp` flushes subnormal inputs and underflowing
    outputs to signed zero, so ratios strictly below ``finfo(work_dtype).tiny`` return ``0.0``
    (absolute error at most ``finfo(work_dtype).tiny``). Similarly, on backends with flush-to-zero
    / denormals-are-zero enabled (such as XLA CPU), a nonzero ``y`` whose entries are all
    subnormal in the working dtype is flushed to zero during rescaling and treated as ``||y||_2 ==
    0`` (for example, ``x = [1e-40] * 8`` and ``y = [2e-40] * 8`` in ``float32`` returns ``NaN``
    rather than ``0.5``).

    Args:
        x: Numerator array (real, complex, or integer).
        y: Denominator array (real, complex, or integer).
        axis: Axis or axes to reduce; ``None`` reduces all elements.
        keepdims: If ``True``, retain reduced axes with length 1.

    Returns:
        Rescaled Euclidean norm ratio ``||x||_2 / ||y||_2`` reduced over ``axis``.
    """
    x_arr = x if isinstance(x, jax.Array) else jnp.asarray(x)
    y_arr = y if isinstance(y, jax.Array) else jnp.asarray(y)
    axis_key = axis if axis is None or isinstance(axis, int) else tuple(axis)
    return _scaled_norm_ratio_impl(x_arr, y_arr, axis=axis_key, keepdims=keepdims)


def safe_hypot(p: ArrayLike, q: ArrayLike) -> jax.Array:
    """Overflow- and underflow-free ``sqrt(p**2 + q**2)`` with zero gradient at ``(0, 0)``.

    Args:
        p: First leg.
        q: Second leg, broadcast against ``p``.

    Returns:
        Element-wise Euclidean hypotenuse of ``p`` and ``q``.
    """
    p_arr, q_arr = jnp.broadcast_arrays(_as_floating(p), _as_floating(q))
    scale = jax.lax.stop_gradient(jnp.maximum(jnp.abs(p_arr), jnp.abs(q_arr)))
    is_zero = scale == 0.0
    divisor = pow2_divisor(scale)
    squares = jnp.square(p_arr / divisor) + jnp.square(q_arr / divisor)
    squares_safe = jnp.where(is_zero, jnp.ones_like(squares), squares)
    return jnp.where(is_zero, jnp.zeros_like(squares), divisor * jnp.sqrt(squares_safe))


def floor_at(x: ArrayLike, min_value: ArrayLike) -> jax.Array:
    """``max(x, min_value)`` implemented via ``jnp.where`` for safe differentiation.

    Preserves ``NaN`` (since ``NaN < min_value`` is ``False``) and avoids bit-equality JVP
    sensitivity in ``jnp.maximum`` on accelerators when backward recomputation differs by 1 ULP.

    Args:
        x: Input values.
        min_value: Lower bound, broadcast against ``x``.

    Returns:
        ``x`` where ``x >= min_value`` or ``x`` is ``NaN``, and ``min_value`` otherwise.
    """
    arr = x if isinstance(x, jax.Array) else jnp.asarray(x)
    return jnp.where(arr < min_value, min_value, arr)


@jax.custom_jvp
def safe_asinh(x: ArrayLike) -> jax.Array:
    """Inverse hyperbolic sine whose derivative ``1 / hypot(1, x)`` does not overflow.

    Below jax 0.12.0 ``jnp.arcsinh`` differentiates through ``x * x``, so its float32 derivative
    is 0 once ``x * x`` overflows.

    Args:
        x: Input values.

    Returns:
        ``arcsinh(x)`` element-wise.
    """
    return jnp.arcsinh(_as_floating(x))


def _safe_asinh_jvp(
    primals: tuple[jax.Array], tangents: tuple[jax.Array]
) -> tuple[jax.Array, jax.Array]:
    """Compute primal and overflow-free tangent for :func:`safe_asinh`.

    Args:
        primals: Single-element tuple containing ``x``.
        tangents: Single-element tuple containing the tangent of ``x``.

    Returns:
        Tuple of ``(asinh(x), tangent / hypot(1, x))``.
    """
    (x,), (t,) = primals, tangents
    return safe_asinh(x), t / safe_hypot(jnp.ones_like(x), x)


safe_asinh.defjvp(_safe_asinh_jvp)


def safe_divide(
    numerator: ArrayLike,
    denominator: ArrayLike,
    *,
    fill_value: float = 0.0,
) -> jax.Array:
    """Element-wise division with zero gradient at ``denominator == 0`` and zero ``eps`` bias.

    Returns ``fill_value`` with zero derivatives when ``denominator == 0`` and ``numerator`` is
    not ``NaN``. Propagates ``NaN`` whenever either ``numerator`` or ``denominator`` is ``NaN``.

    Args:
        numerator: Dividend array or scalar.
        denominator: Divisor array or scalar.
        fill_value: Value returned where ``denominator == 0`` and ``numerator`` is not ``NaN``.

    Returns:
        Exact quotient ``numerator / denominator`` away from zero, and ``fill_value`` at zero.
    """
    num = _as_floating(numerator)
    den = _as_floating(denominator)
    use_fill = (den == 0.0) & ~jnp.isnan(num)
    safe_den = jnp.where(use_fill, 1.0, den)
    return jnp.where(use_fill, fill_value, num / safe_den)


def masked_mean(
    values: ArrayLike,
    mask: ArrayLike | None = None,
    *,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> jax.Array:
    """Mean over all entries or active masked entries with zero-safe division.

    Broadcasts ``mask`` to ``values.shape`` via :func:`as_bool_mask` before summing numerator
    and denominator (matching :func:`numpy.mean` ``where=...`` broadcasting semantics), excludes
    inactive positions via :func:`jax.numpy.where` so non-finite padding at masked positions
    cannot contaminate outputs or gradients, accumulates both numerator and active count in at
    least ``float32`` via :func:`working_float_dtype` (matching :func:`jax.numpy.mean` so
    ``float16`` and ``bfloat16`` counts and sums do not overflow or stagnate while remaining
    safe under ``jax.numpy_dtype_promotion("strict")``), and routes division through
    :func:`safe_divide` so an all-zero mask or empty slice returns ``0.0`` with exact ``0.0``
    gradient under ``jax.debug_nans(True)``.

    Args:
        values: Input array of values to average.
        mask: Optional boolean or numeric validity mask broadcastable to ``values.shape``
            (``True`` or strictly positive entries denote active positions).
        axis: Optional axis or axes over which to reduce. ``None`` reduces over all axes.
        keepdims: If ``True``, retain reduced axes with size ``1``.

    Returns:
        Mean over active entries with the floating dtype of ``values``.
    """
    vals = _as_floating(values)
    acc_dtype = working_float_dtype(vals.dtype)
    active = (
        jnp.ones(vals.shape, dtype=jnp.bool_)
        if mask is None
        else jnp.broadcast_to(as_bool_mask(mask), vals.shape)
    )
    clean_vals = jnp.where(active, vals, jnp.zeros((), dtype=vals.dtype))
    total = jnp.sum(clean_vals, axis=axis, dtype=acc_dtype, keepdims=keepdims)
    count = jnp.sum(active, axis=axis, dtype=acc_dtype, keepdims=keepdims)
    return safe_divide(total, count).astype(vals.dtype)


@functools.partial(jax.custom_jvp, nondiff_argnums=(1,))
def _safe_log_impl(x: jax.Array, fill_value: float) -> jax.Array:
    """Internal custom-JVP natural logarithm with zero derivative at 0 and NaN on ``x < 0``."""
    zero = jnp.zeros((), dtype=x.dtype)
    at_zero = x == zero
    safe = jnp.where(at_zero, jnp.ones((), dtype=x.dtype), x)
    return jnp.where(at_zero, jnp.asarray(fill_value, dtype=x.dtype), jnp.log(safe))


def _safe_log_jvp(
    fill_value: float,
    primals: tuple[jax.Array],
    tangents: tuple[jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """Compute primal and domain-preserving tangent for :func:`safe_log`."""
    (x,), (t,) = primals, tangents
    zero = jnp.zeros((), dtype=x.dtype)
    one = jnp.ones((), dtype=x.dtype)
    at_zero = x == zero
    safe_x = jnp.where(at_zero, one, x)
    if jnp.issubdtype(x.dtype, jnp.complexfloating):
        deriv = jnp.where(at_zero, zero, one / safe_x)
    else:
        in_domain = x >= zero
        denom = in_domain.astype(x.dtype)
        deriv = jnp.where(at_zero, zero, (denom / denom) / safe_x)
    return _safe_log_impl(x, fill_value), deriv * t


_safe_log_impl.defjvp(_safe_log_jvp)


def safe_log(x: ArrayLike, *, fill_value: float = 0.0) -> jax.Array:
    """Element-wise natural logarithm with zero derivative at ``0`` and ``NaN`` preservation.

    Returns ``jnp.log(x)`` for ``x > 0`` with zero additive epsilon bias, ``fill_value`` with
    zero first- and second-order derivatives at ``x == +/-0.0``, and ``NaN`` (in both primal
    and derivative) where ``x < 0`` or ``x`` is ``NaN``.

    Args:
        x: Input values (integers are promoted to default floating-point precision).
        fill_value: Value returned where ``x == +/-0.0``.

    Returns:
        Natural logarithm of ``x`` away from zero, ``fill_value`` at zero, and ``NaN`` on
        negative or ``NaN`` inputs.
    """
    return _safe_log_impl(_as_floating(x), fill_value)


@jax.custom_jvp
def safe_arccos(x: ArrayLike) -> jax.Array:
    """Exact ``arccos(x)`` with finite zero derivative at the endpoints ``x = +/-1``.

    Away from ``+/-1`` the derivative uses ``(1 - x) * (1 + x)`` to prevent catastrophic
    cancellation near the endpoints. Inputs with ``|x| > 1`` or ``NaN`` propagate ``NaN``.

    Args:
        x: Input values in ``[-1, 1]``.

    Returns:
        ``arccos(x)`` element-wise.
    """
    return jnp.arccos(_as_floating(x))


def _safe_arccos_jvp(
    primals: tuple[jax.Array], tangents: tuple[jax.Array]
) -> tuple[jax.Array, jax.Array]:
    """Compute primal and singularity-safe tangent for :func:`safe_arccos`.

    Args:
        primals: Single-element tuple containing ``x``.
        tangents: Single-element tuple containing the tangent of ``x``.

    Returns:
        Tuple of ``(arccos(x), tangent_out)``.
    """
    (x,), (t,) = primals, tangents
    x_arr = _as_floating(x)
    at_endpoint = jnp.abs(x_arr) == 1.0
    one_minus_x2 = (1.0 - x_arr) * (1.0 + x_arr)
    safe_radicand = jnp.where(at_endpoint, 1.0, one_minus_x2)
    deriv = jnp.where(at_endpoint, 0.0, -1.0 / jnp.sqrt(safe_radicand))
    return safe_arccos(x_arr), deriv * t


safe_arccos.defjvp(_safe_arccos_jvp)


@jax.custom_jvp
def safe_arcsin(x: ArrayLike) -> jax.Array:
    """Exact ``arcsin(x)`` with finite zero derivative at the endpoints ``x = +/-1``.

    Away from ``+/-1`` the derivative uses ``(1 - x) * (1 + x)`` to prevent catastrophic
    cancellation near the endpoints. Inputs with ``|x| > 1`` or ``NaN`` propagate ``NaN``.

    Args:
        x: Input values in ``[-1, 1]``.

    Returns:
        ``arcsin(x)`` element-wise.
    """
    return jnp.arcsin(_as_floating(x))


def _safe_arcsin_jvp(
    primals: tuple[jax.Array], tangents: tuple[jax.Array]
) -> tuple[jax.Array, jax.Array]:
    """Compute primal and singularity-safe tangent for :func:`safe_arcsin`.

    Args:
        primals: Single-element tuple containing ``x``.
        tangents: Single-element tuple containing the tangent of ``x``.

    Returns:
        Tuple of ``(arcsin(x), tangent_out)``.
    """
    (x,), (t,) = primals, tangents
    x_arr = _as_floating(x)
    at_endpoint = jnp.abs(x_arr) == 1.0
    one_minus_x2 = (1.0 - x_arr) * (1.0 + x_arr)
    safe_radicand = jnp.where(at_endpoint, 1.0, one_minus_x2)
    deriv = jnp.where(at_endpoint, 0.0, 1.0 / jnp.sqrt(safe_radicand))
    return safe_arcsin(x_arr), deriv * t


safe_arcsin.defjvp(_safe_arcsin_jvp)


@jax.custom_jvp
def safe_atan2(y: ArrayLike, x: ArrayLike) -> jax.Array:
    """Exact ``arctan2(y, x)`` with zero derivative at ``(0, 0)`` and overflow-free tangents.

    JAX's built-in ``atan2`` JVP divides unguarded by ``x**2 + y**2``, producing ``NaN``
    gradients at ``(0, 0)`` and overflowing/underflowing for extreme magnitudes. This primitive
    guards ``(0, 0)`` with a degenerate-branch double-``where`` and rescales ``(x, y)`` by an
    exact power of two in its JVP rule.

    Args:
        y: Sine-like / ordinate component.
        x: Cosine-like / abscissa component.

    Returns:
        ``arctan2(y, x)`` element-wise in ``[-pi, pi]``.
    """
    y_arr, x_arr = jnp.broadcast_arrays(_as_floating(y), _as_floating(x))
    return jnp.arctan2(y_arr, x_arr)


def _safe_atan2_jvp(
    primals: tuple[jax.Array, jax.Array],
    tangents: tuple[jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """Compute primal and origin-safe, overflow-free tangent for :func:`safe_atan2`.

    Args:
        primals: Pair ``(y, x)``.
        tangents: Pair ``(dy, dx)``.

    Returns:
        Tuple of ``(arctan2(y, x), tangent_out)``.
    """
    (y, x), (dy, dx) = primals, tangents
    y_arr, x_arr = jnp.broadcast_arrays(_as_floating(y), _as_floating(x))
    dy_arr, dx_arr = jnp.broadcast_arrays(_as_floating(dy), _as_floating(dx))
    at_origin = (x_arr == 0.0) & (y_arr == 0.0)
    scale = jax.lax.stop_gradient(jnp.maximum(jnp.abs(x_arr), jnp.abs(y_arr)))
    divisor = pow2_divisor(scale)
    x_s = x_arr / divisor
    y_s = y_arr / divisor
    r2_s = jnp.square(x_s) + jnp.square(y_s)
    safe_r2 = jnp.where(at_origin, 1.0, r2_s)
    num = (x_s * dy_arr - y_s * dx_arr) / divisor
    tangent_out = jnp.where(at_origin, 0.0, num / safe_r2)
    return safe_atan2(y_arr, x_arr), tangent_out


safe_atan2.defjvp(_safe_atan2_jvp)
