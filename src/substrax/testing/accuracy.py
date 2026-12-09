"""Accept a computed result by its error in units of its dtype's rounding.

A test of numerical accuracy states its bound in the floating-point format's own unit, the unit
roundoff ``u``, scaled by a property of the problem and never of the method that produced the
result: no stopping tolerance, step count or operation count of the tested code appears in it.
These are LAPACK's test ratios (``TESTING/LIN`` in Reference-LAPACK):

* :func:`backward_error_ratio` is ``dget02``'s
  ``‖b - A x‖₁ / (‖A‖₁ ‖x‖₁ u)``, the normwise backward error of a solve in units of ``u``. It needs
  no exact solution.
* :func:`forward_error_ratio` is ``dget04``'s per-leaf infinity-norm ratio
  ``max_l ‖x_l - x_ref_l‖_∞ / (κ_l ‖x_ref_l‖_∞ u_l)``, the worst-case normwise forward error across
  output leaves against a solution known exactly or computed at higher precision, in units of each
  leaf's ``κ_l u_l``, with the condition number ``κ_l`` known from how the test problem was built.

Both ratios are compared with :data:`THRESHOLD`, LAPACK's ``THRESH``. As in LAPACK, ``u`` is half
the machine epsilon (``INSTALL/dlamch.f``: ``EPS = EPSILON(ZERO) * 0.5``).

:func:`assert_ulp_against_reference` compares a result with a wider reference in units in the last
place of the result. ``chex.assert_trees_all_close_ulp`` alone does not: it compares in the common
type of its two arrays, so a float32 result one unit away from a float64 reference reads as about
5e8 units. The reference is first rounded once to the result's dtype.

The checks run on the host after the computation; nothing here is traced.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Final

import chex
import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import DTypeLike

from substrax.typing import PyTree


__all__ = [
    "THRESHOLD",
    "assert_backward_error",
    "assert_forward_error",
    "assert_ulp_against_reference",
    "backward_error_ratio",
    "forward_error_ratio",
    "unit_roundoff",
]


THRESHOLD: Final = 30.0
"""LAPACK's ``THRESH`` for its linear-equation test ratios (``TESTING/dtest.in``).

No derivation of the value is published; LAPACK Working Note 41 says only that the scaled ratios
are O(1), typically below 10 or 100. One value serves every ratio here, so no test picks its own.
"""


def unit_roundoff(dtype: DTypeLike) -> float:
    """Return ``u``, half the machine epsilon of a floating-point ``dtype``.

    Args:
        dtype: A floating-point dtype, including ``jax.numpy.bfloat16``.

    Returns:
        ``finfo(dtype).eps / 2``: 2^-24 for float32, 2^-53 for float64.

    Raises:
        TypeError: If ``dtype`` is not a floating-point type.
    """
    resolved = jnp.dtype(dtype)
    if not jnp.issubdtype(resolved, jnp.floating):
        raise TypeError(f"unit roundoff is defined for floating-point dtypes, got {resolved}")
    return float(jnp.finfo(resolved).eps) / 2.0


def _host_leaves(tree: PyTree) -> list[np.ndarray]:
    """The pytree's leaves as host arrays, each keeping its dtype; refuse a tree with none."""
    leaves = [np.asarray(leaf) for leaf in jax.tree.leaves(tree)]
    if not leaves:
        raise ValueError("an accuracy ratio needs at least one array, got an empty pytree")
    return leaves


def _flat(tree: PyTree) -> np.ndarray:
    """Flatten a pytree of arrays to one host vector, keeping every leaf's dtype.

    NumPy, not ``jax.flatten_util.ravel_pytree``: jax canonicalises dtypes to its x64 setting, so
    with x64 off it would round a float64 reference to float32 before the ratio is taken.
    """
    return np.concatenate([np.ravel(leaf) for leaf in _host_leaves(tree)])


def _working_dtype(tree: PyTree) -> np.dtype:
    """The floating-point dtype a result was computed in, verifying every leaf is floating-point.

    ``np.result_type``, not ``jnp.result_type``, for the same reason as :func:`_flat`.
    """
    leaves = _host_leaves(tree)
    for leaf in leaves:
        if not jnp.issubdtype(leaf.dtype, jnp.floating):
            raise TypeError(f"an accuracy ratio needs floating-point leaves, got {leaf.dtype}")
    return np.result_type(*[leaf.dtype for leaf in leaves])


def _scaled_l1_norm(vector: np.ndarray) -> tuple[float, int]:
    """Return ``(‖ldexp(vector, -exp)‖₁, exp)`` so 1-norms near ``1e308`` never overflow."""
    max_abs = float(np.max(np.abs(vector)))
    if max_abs == 0.0:
        return 0.0, 0
    _, exp = math.frexp(max_abs)
    return float(np.sum(np.abs(np.ldexp(vector, -exp)))), exp


def backward_error_ratio(  # noqa: DOC503  # TypeError raised by _working_dtype
    apply_a: Callable[[PyTree], PyTree],
    x: PyTree,
    b: PyTree,
    *,
    norm_a: float,
) -> float:
    """Return ``‖b - A x‖₁ / (‖A‖₁ ‖x‖₁ u)``, LAPACK ``dget02``'s ratio.

    Args:
        apply_a: The operator, applied to ``x``'s structure and returning ``b``'s.
        x: The computed solution, a pytree of floating-point arrays.
        b: The right-hand side, with the structure ``apply_a`` returns.
        norm_a: ``‖A‖₁``, from the test problem's construction or a dense norm. A matrix-free
            operator has no cheap norm, so the caller supplies it.

    Returns:
        The ratio (``nan`` if ``x`` or ``apply_a(x)`` contains non-finite values, or ``inf`` if a
        finite residual ratio overflows ``float64``). A backward-stable solve gives a value of order
        one.

    Raises:
        ValueError: If ``norm_a`` is not finite and positive, ``b`` is not finite, or ``x`` is zero.
        TypeError: If any leaf of ``x`` is not floating-point.
    """
    if not math.isfinite(norm_a) or not norm_a > 0.0:
        raise ValueError(f"norm_a must be finite and positive, got {norm_a}")
    unit = unit_roundoff(_working_dtype(x))
    x_vector = _flat(x).astype(np.float64)
    b_vector = _flat(b).astype(np.float64)
    if not np.all(np.isfinite(b_vector)):
        raise ValueError("the backward error requires a finite right-hand side")
    if not np.all(np.isfinite(x_vector)):
        return float("nan")
    ax_vector = _flat(apply_a(x)).astype(np.float64)
    if not np.all(np.isfinite(ax_vector)):
        return float("nan")
    x_mant_l1, exp_x = _scaled_l1_norm(x_vector)
    if x_mant_l1 == 0.0:
        raise ValueError("the backward error is undefined for a zero solution")
    max_ba = max(float(np.max(np.abs(b_vector))), float(np.max(np.abs(ax_vector))))
    if max_ba == 0.0:
        return 0.0
    _, exp_r = math.frexp(max_ba)
    res_scaled = np.ldexp(b_vector, -exp_r) - np.ldexp(ax_vector, -exp_r)
    res_mant_l1, exp_res = _scaled_l1_norm(res_scaled)
    if res_mant_l1 == 0.0:
        return 0.0
    mant_a, exp_a = math.frexp(norm_a)
    mant_u, exp_u = math.frexp(unit)
    mant_ratio = ((res_mant_l1 / mant_a) / x_mant_l1) / mant_u
    try:
        return math.ldexp(mant_ratio, (exp_r + exp_res) - (exp_x + exp_a + exp_u))
    except OverflowError:
        return float("inf")


def _validate_condition_scalar(value: object) -> float:
    """Validate one scalar condition number ``κ ≥ 1`` and return it as a ``float``."""
    if isinstance(value, bool):
        raise TypeError("a condition number must be a real number, got bool")
    arr = np.asarray(value)
    if arr.ndim != 0 or not (
        np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)
    ):
        raise TypeError(f"a condition number leaf must be a real scalar, got {type(value)}")
    scalar = float(arr)
    if not math.isfinite(scalar) or not scalar >= 1.0:
        raise ValueError(f"a condition number must be finite and at least 1, got {scalar}")
    return scalar


def _resolve_leaf_conditions(
    condition: float | PyTree,
    treedef: object,
    num_leaves: int,
) -> list[float]:
    """Resolve a scalar or pytree ``condition`` into one validated ``float`` per leaf."""
    if isinstance(condition, int | float | np.number) or (
        isinstance(condition, jax.Array | np.ndarray) and np.asarray(condition).ndim == 0
    ):
        return [_validate_condition_scalar(condition)] * num_leaves
    cond_leaves, cond_treedef = jax.tree.flatten(condition)
    if cond_treedef != treedef:
        raise ValueError(
            f"condition pytree structure {cond_treedef} does not match result structure {treedef}"
        )
    return [_validate_condition_scalar(leaf) for leaf in cond_leaves]


def _validate_forward_leaf_pair(lx: np.ndarray, lref: np.ndarray) -> np.ndarray:
    """Validate one ``(result, reference)`` leaf pair and return ``lref`` cast to ``float64``."""
    if not jnp.issubdtype(lx.dtype, jnp.floating):
        raise TypeError(f"an accuracy ratio needs floating-point leaves, got {lx.dtype}")
    if lx.shape != lref.shape:
        raise ValueError(f"result and reference differ in shape: {lx.shape} and {lref.shape}")
    if lref.size == 0:
        raise ValueError("an accuracy ratio needs non-empty array leaves, got a zero-size leaf")
    lref_64 = lref.astype(np.float64)
    if not np.all(np.isfinite(lref_64)):
        raise ValueError("the forward error requires a finite reference")
    return lref_64


def _validate_forward_leaves(
    x_leaves: list[object],
    ref_leaves: list[object],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Validate per-leaf dtypes, shapes, finiteness, and non-zero total reference norm."""
    host_x = [np.asarray(leaf) for leaf in x_leaves]
    host_ref = [np.asarray(leaf) for leaf in ref_leaves]
    ref_64_leaves = [
        _validate_forward_leaf_pair(lx, lref) for lx, lref in zip(host_x, host_ref, strict=True)
    ]
    if not any(float(np.max(np.abs(lref_64))) > 0.0 for lref_64 in ref_64_leaves):
        raise ValueError(
            "the relative forward error is undefined when every reference leaf is zero; bound "
            "the absolute error by the problem's scale instead"
        )
    return host_x, ref_64_leaves


def _leaf_forward_ratio(lx: np.ndarray, lref_64: np.ndarray, cond: float) -> float:
    """Compute ``‖lx - lref‖_∞ / (cond ‖lref‖_∞ u_leaf)`` without intermediate overflow."""
    unit = unit_roundoff(lx.dtype)
    lx_64 = lx.astype(np.float64)
    ref_norm = float(np.max(np.abs(lref_64)))
    x_norm = float(np.max(np.abs(lx_64)))
    if ref_norm == 0.0:
        return 0.0 if x_norm == 0.0 else 1.0 / unit
    _, exp_max = math.frexp(max(x_norm, ref_norm))
    diff_scaled = float(np.max(np.abs(np.ldexp(lx_64, -exp_max) - np.ldexp(lref_64, -exp_max))))
    if diff_scaled == 0.0:
        return 0.0
    mant_ref, exp_ref = math.frexp(ref_norm)
    mant_c, exp_c = math.frexp(cond)
    mant_u, exp_u = math.frexp(unit)
    mant_ratio = ((diff_scaled / mant_ref) / mant_c) / mant_u
    try:
        return math.ldexp(mant_ratio, exp_max - (exp_ref + exp_c + exp_u))
    except OverflowError:
        return float("inf")


def forward_error_ratio(  # noqa: DOC503  # TypeError raised by _validate_forward_leaves
    x: PyTree, x_ref: PyTree, *, condition: float | PyTree
) -> float:
    """Return ``max_l ‖x_l - x_ref_l‖_∞ / (κ_l ‖x_ref_l‖_∞ u_l)``, LAPACK ``dget04``'s ratio.

    Adapts Reference-LAPACK ``TESTING/LIN/dget04.f`` (lines 147-172) from multiple right-hand-side
    columns to pytree leaves (with ``κ_l = 1 / RCOND``):

    * **Across pytree leaves:** evaluates each leaf independently using that leaf's own
      :func:`unit_roundoff` ``u_l`` and condition ``κ_l``, then takes the maximum across leaves so
      a large-magnitude leaf never masks a small-magnitude leaf and a ``float32`` leaf beside a
      ``float64`` leaf is judged at ``float32`` roundoff. An all-zero reference leaf beside at least
      one non-zero reference leaf contributes ``0.0`` when ``x_l`` is identically zero and
      ``1 / u_l`` otherwise (``dget04.f``, lines 162-166); a reference pytree where every leaf is
      zero is refused with ``ValueError``.
    * **Within one array leaf:** scores the entire leaf (regardless of array rank, including 2-D
      matrices and higher-rank tensors, without splitting 2-D columns) as one infinity-norm block
      ``‖x_l - x_ref_l‖_∞ / ‖x_ref_l‖_∞`` paired with one scalar ``κ_l``. A single bad element is
      not averaged down by the leaf's length, while entries or columns within the same leaf that are
      much smaller than ``‖x_ref_l‖_∞`` are measured relative to ``‖x_ref_l‖_∞`` (place quantities
      of disparate scales in separate pytree leaves when each requires its own relative scale).

    Args:
        x: The computed result, a pytree of floating-point arrays in their working precision.
        x_ref: The exact or higher-precision solution, with the same pytree container structure and
            per-leaf shapes.
        condition: Either a scalar condition number ``κ ≥ 1`` broadcast across all leaves, or a
            pytree of scalar condition numbers ``κ_l ≥ 1`` matching ``x``'s structure.
            For an invertible linear system
            ``κ(A) = ‖A‖ ‖A⁻¹‖ ≥ 1``, a computed value can fall slightly below ``1`` only by
            rounding (whereas a value well below ``1`` indicates an error in computing ``κ(A)``);
            for a general nonlinear or constant map ``f(x)``, the differential sensitivity can
            legitimately lie in ``[0, 1)``, and differential bounds floor ``κ`` at ``1.0``
            because rounding the output itself contributes ``O(u)`` error.

    Returns:
        The maximum per-leaf ratio (``nan`` if any leaf of ``x`` contains non-finite values, or
        ``inf`` if a finite error ratio overflows ``float64``). A result at the dtype's limit for
        the problem gives a value of order one.

    Raises:
        ValueError: If any ``condition`` is not finite or ``< 1``, pytree container structures or
            leaf shapes differ, any leaf is empty, any reference leaf is not finite, or every
            reference leaf is zero.
        TypeError: If any leaf of ``x`` is not floating-point or ``condition`` is not numeric.
    """
    x_leaves, x_treedef = jax.tree.flatten(x)
    ref_leaves, ref_treedef = jax.tree.flatten(x_ref)
    if not x_leaves or not ref_leaves:
        raise ValueError("an accuracy ratio needs at least one array, got an empty pytree")
    if x_treedef != ref_treedef:
        raise ValueError(
            f"result and reference differ in pytree structure: {x_treedef} and {ref_treedef}"
        )
    conds = _resolve_leaf_conditions(condition, x_treedef, len(x_leaves))
    host_x, ref_64_leaves = _validate_forward_leaves(x_leaves, ref_leaves)
    for lx in host_x:
        if not np.all(np.isfinite(lx)):
            return float("nan")
    return max(
        _leaf_forward_ratio(lx, lref_64, cond)
        for lx, lref_64, cond in zip(host_x, ref_64_leaves, conds, strict=True)
    )


def _format_range(values: list[float], fmt: str) -> str:
    """Format one value or a ``min..max`` span when leaves carry distinct values."""
    low, high = min(values), max(values)
    if low == high:
        return format(low, fmt)
    return f"{format(low, fmt)}..{format(high, fmt)}"


def _refusal(
    kind: str, what: str, ratio: float, threshold: float, unit_text: str, extra: str
) -> str:
    """The message for a non-finite ratio, an overflowed ratio, or one reaching its threshold."""
    if math.isnan(ratio):
        return (
            f"{what}: {kind} is not finite ({ratio}) because the computed result contains "
            f"non-finite values (u = {unit_text}{extra})."
        )
    if math.isinf(ratio):
        return (
            f"{what}: {kind} overflowed float64 ({ratio}), above the threshold {threshold:g} "
            f"(u = {unit_text}{extra})."
        )
    return (
        f"{what}: {kind} is {ratio:.3g} in its units, above the threshold {threshold:g} "
        f"(u = {unit_text}{extra}). The threshold is LAPACK's THRESH; a larger ratio means the "
        "result is less accurate than its dtype allows for this problem."
    )


def assert_backward_error(
    apply_a: Callable[[PyTree], PyTree],
    x: PyTree,
    b: PyTree,
    *,
    norm_a: float,
    what: str,
    threshold: float = THRESHOLD,
) -> None:
    """Assert :func:`backward_error_ratio` is below ``threshold``.

    Args:
        apply_a: The operator.
        x: The computed solution.
        b: The right-hand side.
        norm_a: ``‖A‖₁``.
        what: Name of the checked result, for the message.
        threshold: The acceptance threshold; LAPACK's by default.

    Raises:
        AssertionError: If the ratio is non-finite or reaches ``threshold``.
    """
    ratio = backward_error_ratio(apply_a, x, b, norm_a=norm_a)
    if not ratio < threshold:
        unit_text = f"{unit_roundoff(_working_dtype(x)):.3g}"
        raise AssertionError(_refusal("backward error", what, ratio, threshold, unit_text, ""))


def assert_forward_error(
    x: PyTree,
    x_ref: PyTree,
    *,
    condition: float | PyTree,
    what: str,
    threshold: float = THRESHOLD,
) -> None:
    """Assert :func:`forward_error_ratio` is below ``threshold``.

    Args:
        x: The computed result.
        x_ref: The exact or higher-precision solution.
        condition: Scalar or per-leaf condition number matching ``x``.
        what: Name of the checked result, for the message.
        threshold: The acceptance threshold; LAPACK's by default.

    Raises:
        AssertionError: If the ratio is non-finite or reaches ``threshold``.
    """
    ratio = forward_error_ratio(x, x_ref, condition=condition)
    if not ratio < threshold:
        x_leaves, x_treedef = jax.tree.flatten(x)
        units = [unit_roundoff(np.asarray(leaf).dtype) for leaf in x_leaves]
        conds = _resolve_leaf_conditions(condition, x_treedef, len(x_leaves))
        unit_text = _format_range(units, ".3g")
        extra = f", condition {_format_range(conds, 'g')}"
        raise AssertionError(_refusal("forward error", what, ratio, threshold, unit_text, extra))


def assert_ulp_against_reference(x: PyTree, reference: PyTree, *, max_ulp: int, what: str) -> None:
    """Assert ``x`` is within ``max_ulp`` units in its last place of a wider ``reference``.

    The reference is rounded once to each leaf's dtype, an error of at most half a unit, before
    ``chex.assert_trees_all_close_ulp`` counts the units, so the count is in the result's units and
    not in the reference's. When a wider finite reference overflows the target dtype (for example
    ``1e39`` in ``float32``), ``±inf`` is the IEEE-754 rounded target value and compares at ``0``
    ULP, matching ``numpy.testing.assert_array_max_ulp``.

    Args:
        x: The computed result, a pytree of floating-point arrays.
        reference: An exact or higher-precision value with the same structure.
        max_ulp: The largest distance allowed, in units in the last place of ``x``.
        what: Name of the checked result, for the message.

    Raises:
        ValueError: If ``reference`` contains ``NaN`` values.
        AssertionError: If ``x`` contains ``NaN`` values or any element is farther than
            ``max_ulp`` (including non-matching infinities).
    """
    if np.any(np.isnan(_flat(reference))):
        raise ValueError("the ULP comparison requires a non-NaN reference")
    if np.any(np.isnan(_flat(x))):
        raise AssertionError(f"{what}: result contains NaN values")
    with np.errstate(over="ignore"):
        rounded = jax.tree.map(
            lambda leaf, ref: np.asarray(ref, dtype=np.asarray(leaf).dtype), x, reference
        )
    try:
        chex.assert_trees_all_close_ulp(x, rounded, maxulp=max_ulp)
    except AssertionError as error:
        raise AssertionError(f"{what}: {error}") from error
