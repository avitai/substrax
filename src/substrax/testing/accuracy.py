"""Accept a computed result by its error in units of its dtype's rounding.

A test of numerical accuracy states its bound in the floating-point format's own unit, the unit
roundoff ``u``, scaled by a property of the problem and never of the method that produced the
result: no stopping tolerance, step count or operation count of the tested code appears in it.
These are LAPACK's test ratios (``TESTING/LIN`` in Reference-LAPACK):

* :func:`backward_error_ratio` is ``dget02``'s
  ``‖b - A x‖₁ / (‖A‖₁ ‖x‖₁ u)``, the normwise backward error of a solve in units of ``u``. It needs
  no exact solution.
* :func:`forward_error_ratio` is ``dget04``'s ``‖x - x_ref‖₁ / (κ ‖x_ref‖₁ u)``, the forward error
  against a solution known exactly or computed at higher precision, in units of ``κ u``, with the
  condition number ``κ`` known from how the test problem was built.

Both are compared with :data:`THRESHOLD`, LAPACK's ``THRESH``. As in LAPACK, ``u`` is half the
machine epsilon (``INSTALL/dlamch.f``: ``EPS = EPSILON(ZERO) * 0.5``).

:func:`assert_ulp_against_reference` compares a result with a wider reference in units in the last
place of the result. ``chex.assert_trees_all_close_ulp`` alone does not: it compares in the common
type of its two arrays, so a float32 result one unit away from a float64 reference reads as about
5e8 units. The reference is first rounded once to the result's dtype.

The checks run on the host after the computation; nothing here is traced.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Final

import chex
import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import DTypeLike

from substrax.typing import PyTree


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
    """The floating-point dtype a result was computed in, read before any widening.

    ``np.result_type``, not ``jnp.result_type``, for the same reason as :func:`_flat`.
    """
    dtype = np.result_type(*[leaf.dtype for leaf in _host_leaves(tree)])
    if not jnp.issubdtype(dtype, jnp.floating):
        raise TypeError(f"an accuracy ratio needs a floating-point result, got {dtype}")
    return dtype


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
        x: The computed solution, a pytree of arrays.
        b: The right-hand side, with the structure ``apply_a`` returns.
        norm_a: ``‖A‖₁``, from the test problem's construction or a dense norm. A matrix-free
            operator has no cheap norm, so the caller supplies it.

    Returns:
        The ratio. A backward-stable solve gives a value of order one.

    Raises:
        ValueError: If ``norm_a`` is not positive or ``x`` is zero.
        TypeError: If ``x`` is not floating-point.
    """
    if not norm_a > 0.0:
        raise ValueError(f"norm_a must be positive, got {norm_a}")
    unit = unit_roundoff(_working_dtype(x))
    x_vector = _flat(x).astype(np.float64)
    residual = _flat(b).astype(np.float64) - _flat(apply_a(x)).astype(np.float64)
    x_norm = float(np.linalg.norm(x_vector, 1))
    if x_norm == 0.0:
        raise ValueError("the backward error is undefined for a zero solution")
    return float(np.linalg.norm(residual, 1)) / (norm_a * x_norm * unit)


def forward_error_ratio(  # noqa: DOC503  # TypeError raised by _working_dtype
    x: PyTree, x_ref: PyTree, *, condition: float
) -> float:
    """Return ``‖x - x_ref‖₁ / (κ ‖x_ref‖₁ u)``, LAPACK ``dget04``'s ratio with ``κ = 1/RCOND``.

    Args:
        x: The computed result, a pytree of arrays in its working precision.
        x_ref: The exact or higher-precision solution, with the same structure.
        condition: The problem's condition number ``κ ≥ 1``, known from its construction. A
            condition computed in floating point can round to just below 1, for example a
            sum's ``Σ‖tᵢ‖ / ‖Σ tᵢ‖`` with one dominant term. Clamp it with ``max(1.0, κ)`` only
            after checking that the shortfall is that small: a value well below 1 means ``κ``
            was computed wrongly, and the clamp would hide it.

    Returns:
        The ratio. A result at the dtype's limit for the problem gives a value of order one.

    Raises:
        ValueError: If ``condition < 1``, the reference is zero, or the shapes differ.
        TypeError: If ``x`` is not floating-point.
    """
    if not condition >= 1.0:
        raise ValueError(f"a condition number is at least 1, got {condition}")
    unit = unit_roundoff(_working_dtype(x))
    x_vector = _flat(x).astype(np.float64)
    ref_vector = _flat(x_ref).astype(np.float64)
    if x_vector.shape != ref_vector.shape:
        raise ValueError(
            f"result and reference differ in size: {x_vector.shape} and {ref_vector.shape}"
        )
    ref_norm = float(np.linalg.norm(ref_vector, 1))
    if ref_norm == 0.0:
        raise ValueError(
            "the relative forward error is undefined for a zero reference; bound the absolute "
            "error by the problem's scale instead"
        )
    return float(np.linalg.norm(x_vector - ref_vector, 1)) / (condition * ref_norm * unit)


def _refusal(kind: str, what: str, ratio: float, threshold: float, unit: float, extra: str) -> str:
    """The message for a ratio at or above its threshold."""
    return (
        f"{what}: {kind} is {ratio:.3g} in its units, above the threshold {threshold:g} "
        f"(u = {unit:.3g}{extra}). The threshold is LAPACK's THRESH; a larger ratio means the "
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
        AssertionError: If the ratio reaches ``threshold``.
    """
    ratio = backward_error_ratio(apply_a, x, b, norm_a=norm_a)
    if ratio >= threshold:
        unit = unit_roundoff(_working_dtype(x))
        raise AssertionError(_refusal("backward error", what, ratio, threshold, unit, ""))


def assert_forward_error(
    x: PyTree,
    x_ref: PyTree,
    *,
    condition: float,
    what: str,
    threshold: float = THRESHOLD,
) -> None:
    """Assert :func:`forward_error_ratio` is below ``threshold``.

    Args:
        x: The computed result.
        x_ref: The exact or higher-precision solution.
        condition: The problem's condition number.
        what: Name of the checked result, for the message.
        threshold: The acceptance threshold; LAPACK's by default.

    Raises:
        AssertionError: If the ratio reaches ``threshold``.
    """
    ratio = forward_error_ratio(x, x_ref, condition=condition)
    if ratio >= threshold:
        unit = unit_roundoff(_working_dtype(x))
        extra = f", condition {condition:g}"
        raise AssertionError(_refusal("forward error", what, ratio, threshold, unit, extra))


def assert_ulp_against_reference(x: PyTree, reference: PyTree, *, max_ulp: int, what: str) -> None:
    """Assert ``x`` is within ``max_ulp`` units in its last place of a wider ``reference``.

    The reference is rounded once to each leaf's dtype, an error of at most half a unit, before
    ``chex.assert_trees_all_close_ulp`` counts the units, so the count is in the result's units and
    not in the reference's.

    Args:
        x: The computed result, a pytree of floating-point arrays.
        reference: An exact or higher-precision value with the same structure.
        max_ulp: The largest distance allowed, in units in the last place of ``x``.
        what: Name of the checked result, for the message.

    Raises:
        AssertionError: If any element is farther than ``max_ulp``.
    """
    rounded = jax.tree.map(
        lambda leaf, ref: np.asarray(ref, dtype=np.asarray(leaf).dtype), x, reference
    )
    try:
        chex.assert_trees_all_close_ulp(x, rounded, maxulp=max_ulp)
    except AssertionError as error:
        raise AssertionError(f"{what}: {error}") from error
