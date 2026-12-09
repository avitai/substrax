"""``substrax.testing.accuracy`` accepts a result by its error in units of the dtype's rounding.

The ratios are LAPACK's test ratios (``TESTING/LIN/dget02.f`` and ``dget04.f``), with ``EPS`` the
unit roundoff (``INSTALL/dlamch.f``) and the threshold LAPACK's ``THRESH``. Each check has a
control that the same assertion must refuse.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import chex
import jax
import numpy as np
import pytest

from substrax.testing.accuracy import (
    assert_backward_error,
    assert_forward_error,
    assert_ulp_against_reference,
    backward_error_ratio,
    forward_error_ratio,
    THRESHOLD,
    unit_roundoff,
)


def _well_posed_system(size: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """A float64 matrix and right-hand side, diagonally dominant so the solve is well posed."""
    generator = np.random.default_rng(seed)
    matrix = generator.standard_normal((size, size)) + size * np.eye(size)
    return matrix, generator.standard_normal(size)


def _conditioned_system(size: int, condition: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """``Q diag(s) Qᵀ`` with singular values from 1 down to ``1 / condition``, and a solution."""
    generator = np.random.default_rng(seed)
    orthogonal, _ = np.linalg.qr(generator.standard_normal((size, size)))
    values = np.logspace(0.0, -np.log10(condition), size)
    return (orthogonal * values) @ orthogonal.T, generator.standard_normal(size)


@pytest.mark.parametrize(
    ("dtype", "expected"),
    [
        (np.float32, 2.0**-24),
        (np.float64, 2.0**-53),
        (np.float16, 2.0**-11),
        (jax.numpy.bfloat16, 2.0**-8),
    ],
)
def test_unit_roundoff_is_half_of_machine_epsilon(dtype: type, expected: float) -> None:
    assert unit_roundoff(dtype) == expected


def test_the_threshold_is_lapacks() -> None:
    assert THRESHOLD == 30.0


def test_a_backward_stable_solve_is_accepted_and_a_perturbed_one_refused() -> None:
    matrix, rhs = _well_posed_system(size=50, seed=0)
    solution = np.linalg.solve(matrix, rhs)
    norm_a = float(np.linalg.norm(matrix, 1))

    def apply_a(x: np.ndarray) -> np.ndarray:
        return matrix @ x

    ratio = backward_error_ratio(apply_a, solution, rhs, norm_a=norm_a)
    assert ratio < THRESHOLD
    assert_backward_error(apply_a, solution, rhs, norm_a=norm_a, what="LU solve")

    perturbed = solution.copy()
    perturbed[0] += 1e3 * unit_roundoff(np.float64) * float(np.linalg.norm(solution, 1))
    assert backward_error_ratio(apply_a, perturbed, rhs, norm_a=norm_a) >= THRESHOLD
    with pytest.raises(AssertionError, match="backward error"):
        assert_backward_error(apply_a, perturbed, rhs, norm_a=norm_a, what="perturbed solve")


def test_a_float32_solve_meets_its_forward_error_limit_and_a_worse_one_does_not() -> None:
    condition = 1e3
    matrix, exact = _conditioned_system(size=40, condition=condition, seed=1)
    rhs = matrix @ exact
    solution = np.linalg.solve(matrix.astype(np.float32), rhs.astype(np.float32))

    assert forward_error_ratio(solution, exact, condition=condition) < THRESHOLD
    assert_forward_error(solution, exact, condition=condition, what="float32 solve")

    unit = unit_roundoff(np.float32)
    direction = np.ones_like(exact) / np.linalg.norm(np.ones_like(exact), 1)
    error = 100.0 * condition * unit * float(np.linalg.norm(exact, 1))
    worse = (exact + error * direction).astype(np.float32)
    with pytest.raises(AssertionError, match="forward error"):
        assert_forward_error(worse, exact, condition=condition, what="degraded solve")


def test_a_ulp_comparison_against_a_wider_reference_counts_ulps_of_the_result() -> None:
    reference = np.float64(1.0)
    one_ulp_above = np.asarray(np.float32(1.0) + np.spacing(np.float32(1.0)))

    assert_ulp_against_reference(one_ulp_above, reference, max_ulp=1, what="one float32 ULP")

    # The control: chex compares in the arrays' common type, so the same pair read directly
    # counts float64 ULPs, hundreds of millions of them.
    with pytest.raises(AssertionError):
        chex.assert_trees_all_close_ulp(one_ulp_above, np.asarray(reference), maxulp=1)


def test_a_ulp_comparison_refuses_a_result_two_ulps_away() -> None:
    reference = np.float64(1.0)
    two_ulps_above = np.asarray(np.nextafter(np.nextafter(np.float32(1.0), 2.0), 2.0))
    with pytest.raises(AssertionError):
        assert_ulp_against_reference(two_ulps_above, reference, max_ulp=1, what="two ULPs")


def test_pytree_operands_give_the_ratio_of_their_flattened_arrays() -> None:
    matrix, rhs = _well_posed_system(size=6, seed=2)
    solution = np.linalg.solve(matrix, rhs)
    norm_a = float(np.linalg.norm(matrix, 1))

    def apply_flat(x: np.ndarray) -> np.ndarray:
        return matrix @ x

    def apply_tree(x: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        product = matrix @ np.concatenate([x["a"], x["b"]])
        return {"a": product[:2], "b": product[2:]}

    flat = backward_error_ratio(apply_flat, solution, rhs, norm_a=norm_a)
    tree = backward_error_ratio(
        apply_tree,
        {"a": solution[:2], "b": solution[2:]},
        {"a": rhs[:2], "b": rhs[2:]},
        norm_a=norm_a,
    )
    assert tree == flat


def test_a_failure_names_the_ratio_the_threshold_the_unit_and_the_condition() -> None:
    exact = np.array([1.0, 2.0, 3.0])
    wrong = (exact * 1.01).astype(np.float32)
    with pytest.raises(AssertionError) as raised:
        assert_forward_error(wrong, exact, condition=10.0, what="named check")
    message = str(raised.value)
    for fragment in ("named check", "forward error", "30", "u = ", "condition 10"):
        assert fragment in message


@pytest.mark.parametrize(
    ("call", "error"),
    [
        (lambda: forward_error_ratio(np.ones(3), np.ones(3), condition=0.5), ValueError),
        (lambda: forward_error_ratio(np.ones(3), np.zeros(3), condition=2.0), ValueError),
        (
            lambda: forward_error_ratio(np.ones(3, dtype=np.int32), np.ones(3), condition=2.0),
            TypeError,
        ),
        (lambda: forward_error_ratio({}, {}, condition=2.0), ValueError),
        (
            lambda: backward_error_ratio(lambda x: x, np.zeros(3), np.ones(3), norm_a=1.0),
            ValueError,
        ),
        (lambda: forward_error_ratio(np.ones(3), np.ones(4), condition=2.0), ValueError),
        (
            lambda: backward_error_ratio(lambda x: x, np.ones(3), np.ones(3), norm_a=0.0),
            ValueError,
        ),
        (lambda: unit_roundoff(np.int32), TypeError),
    ],
    ids=[
        "condition below one",
        "zero reference",
        "integer result",
        "empty pytree",
        "zero solution",
        "mismatched shapes",
        "non-positive operator norm",
        "integer dtype",
    ],
)
def test_arguments_that_make_a_ratio_meaningless_are_refused(
    call: Callable[[], object], error: type[Exception]
) -> None:
    with pytest.raises(error):
        call()


def test_float64_operands_keep_their_precision_with_x64_off() -> None:
    # 1e-12 is below float32's resolution at 1, so a ratio taken after jax canonicalised the
    # arrays to float32 would read zero. NumPy keeps float64 whatever jax's x64 setting is.
    assert not jax.config.read("jax_enable_x64")
    result = np.array([1.0 + 1e-12, 1.0])
    reference = np.array([1.0, 1.0])
    expected = 1e-12 / (np.linalg.norm(reference, 1) * unit_roundoff(np.float64))
    assert forward_error_ratio(result, reference, condition=1.0) == pytest.approx(
        expected, rel=1e-3
    )


def test_an_empty_pytree_is_refused_by_this_module_not_by_numpy() -> None:
    with pytest.raises(ValueError, match="empty pytree"):
        forward_error_ratio({}, {}, condition=2.0)
    with pytest.raises(ValueError, match="empty pytree"):
        backward_error_ratio(lambda x: x, np.ones(2), {}, norm_a=1.0)


@pytest.mark.parametrize(
    "non_finite",
    [np.nan, np.inf, -np.inf],
    ids=["nan", "pos_inf", "neg_inf"],
)
def test_non_finite_computed_results_are_refused_by_accuracy_assertions(
    non_finite: float,
) -> None:
    computed = np.array([non_finite, 1.0], dtype=np.float32)
    reference = np.array([1.0, 1.0], dtype=np.float64)

    fwd_ratio = forward_error_ratio(computed, reference, condition=1.0)
    assert math.isnan(fwd_ratio)
    with pytest.raises(AssertionError, match="non-finite values") as fwd_err:
        assert_forward_error(computed, reference, condition=1.0, what="non-finite forward check")
    assert "above the threshold" not in str(fwd_err.value)

    bwd_ratio = backward_error_ratio(lambda x: x, computed, reference, norm_a=1.0)
    assert math.isnan(bwd_ratio)
    with pytest.raises(AssertionError, match="non-finite values") as bwd_err:
        assert_backward_error(
            lambda x: x,
            computed,
            reference,
            norm_a=1.0,
            what="non-finite backward check",
        )
    assert "above the threshold" not in str(bwd_err.value)

    # Also refuse non-finite operator output for finite x.
    nan_op_ratio = backward_error_ratio(
        lambda v: v * non_finite,
        np.ones(2, dtype=np.float32),
        reference,
        norm_a=1.0,
    )
    assert math.isnan(nan_op_ratio)
    zero_op_ratio = backward_error_ratio(
        np.zeros_like, computed, np.zeros(2, dtype=np.float64), norm_a=1.0
    )
    assert math.isnan(zero_op_ratio)
    with pytest.raises(AssertionError, match="backward error"):
        assert_backward_error(
            np.zeros_like,
            computed,
            np.zeros(2, dtype=np.float64),
            norm_a=1.0,
            what="infinite x mapped to zero",
        )

    with pytest.raises(AssertionError):
        assert_ulp_against_reference(
            computed,
            reference,
            max_ulp=1,
            what="non-finite ULP check",
        )


def test_near_max_float64_norms_and_overflow_to_inf_ulp_behave_accurately() -> None:
    # 1e308 vectors overflow a bare 1-norm sum; scaled powers of two keep backward/forward exact.
    x_huge = np.array([1.0e308, -1.0e308], dtype=np.float64)
    assert_backward_error(lambda v: v, x_huge, x_huge, norm_a=1.0, what="exact 1e308 solve")
    assert_forward_error(x_huge, x_huge, condition=1.0, what="exact 1e308 forward")

    b_perturbed = x_huge * (1.0 + 1.0e-6)
    with pytest.raises(AssertionError, match="backward error"):
        assert_backward_error(
            lambda v: v, x_huge, b_perturbed, norm_a=1.0, what="perturbed 1e308 solve"
        )
    with pytest.raises(AssertionError, match="forward error"):
        assert_forward_error(x_huge, b_perturbed, condition=1.0, what="perturbed 1e308 forward")

    # Float32 overflow of 1e39 rounds to +inf in IEEE-754 (0 ULP), as do matching infinities.
    assert_ulp_against_reference(
        np.float32(np.inf), np.float64(1.0e39), max_ulp=1, what="rounded float32 overflow"
    )
    assert_ulp_against_reference(
        np.float32(-np.inf), np.float64(-np.inf), max_ulp=0, what="equal negative infinities"
    )
    with pytest.raises(AssertionError):
        assert_ulp_against_reference(
            np.float32(np.inf), np.float64(-np.inf), max_ulp=1, what="opposite infinities"
        )


def test_finite_ratio_overflow_reports_overflow_rather_than_non_finite_values() -> None:
    huge_x = np.array([1.0e200], dtype=np.float64)
    tiny_ref = np.array([1.0e-200], dtype=np.float64)

    fwd = forward_error_ratio(huge_x, tiny_ref, condition=1.0)
    assert math.isinf(fwd)
    assert fwd > 0.0
    with pytest.raises(AssertionError, match="overflowed float64") as fwd_err:
        assert_forward_error(huge_x, tiny_ref, condition=1.0, what="finite forward overflow")
    assert "contains non-finite values" not in str(fwd_err.value)

    bwd = backward_error_ratio(lambda x: x, tiny_ref, huge_x, norm_a=1.0)
    assert math.isinf(bwd)
    assert bwd > 0.0
    with pytest.raises(AssertionError, match="overflowed float64") as bwd_err:
        assert_backward_error(
            lambda x: x, tiny_ref, huge_x, norm_a=1.0, what="finite backward overflow"
        )
    assert "contains non-finite values" not in str(bwd_err.value)

    # Zero RHS and zero operator image on a non-zero solution yield exact zero backward error.
    assert backward_error_ratio(np.zeros_like, np.ones(2), np.zeros(2), norm_a=1.0) == 0.0


@pytest.mark.parametrize(
    "computed",
    [
        np.array([1.0, 1.0], dtype=np.float32),
        np.array([np.nan, 1.0], dtype=np.float32),
    ],
    ids=["finite_computed", "nan_computed"],
)
@pytest.mark.parametrize(
    "bad_ref",
    [
        np.array([np.nan, 1.0], dtype=np.float64),
        np.array([np.inf, 1.0], dtype=np.float64),
    ],
    ids=["nan_reference", "inf_reference"],
)
def test_non_finite_references_and_parameters_raise_value_error(
    computed: np.ndarray,
    bad_ref: np.ndarray,
) -> None:
    with pytest.raises(ValueError, match="finite reference"):
        assert_forward_error(computed, bad_ref, condition=1.0, what="bad ref forward")
    with pytest.raises(ValueError, match="finite right-hand side"):
        assert_backward_error(lambda x: x, computed, bad_ref, norm_a=1.0, what="bad rhs backward")
    if np.any(np.isnan(bad_ref)):
        with pytest.raises(ValueError, match="non-NaN reference"):
            assert_ulp_against_reference(computed, bad_ref, max_ulp=1, what="nan ref ulp")
    else:
        with pytest.raises(AssertionError):
            assert_ulp_against_reference(computed, bad_ref, max_ulp=1, what="inf ref vs finite ulp")

    finite_ref = np.array([1.0, 1.0], dtype=np.float64)
    with pytest.raises(ValueError, match="finite and at least 1"):
        forward_error_ratio(computed, finite_ref, condition=float("nan"))
    with pytest.raises(ValueError, match="finite and positive"):
        backward_error_ratio(lambda x: x, computed, finite_ref, norm_a=float("nan"))


def test_tiny_and_huge_operator_norms_do_not_underflow_or_overflow_backward_ratio() -> None:
    matrix, rhs = _well_posed_system(size=50, seed=3)
    solution = np.linalg.solve(matrix, rhs)

    for scale in (1.0e-293, 1.0e-296, 1.0e-300):
        scaled_a = matrix * scale
        scaled_b = rhs * scale
        norm_a = float(np.linalg.norm(scaled_a, 1))
        ratio = backward_error_ratio(lambda v, a=scaled_a: a @ v, solution, scaled_b, norm_a=norm_a)
        assert math.isfinite(ratio)
        assert ratio < THRESHOLD
        assert_backward_error(
            lambda v, a=scaled_a: a @ v,
            solution,
            scaled_b,
            norm_a=norm_a,
            what=f"scaled {scale:g} solve",
        )

    tiny_eye_scale = 1.0e-300
    x_vec = np.array([1.0, -2.0, 0.5], dtype=np.float64)
    b_vec = tiny_eye_scale * x_vec
    assert (
        backward_error_ratio(lambda v: tiny_eye_scale * v, x_vec, b_vec, norm_a=tiny_eye_scale)
        == 0.0
    )
    perturbed = x_vec.copy()
    perturbed[0] += 1.0e3 * unit_roundoff(np.float64) * float(np.linalg.norm(x_vec, 1))
    tiny_perturbed_ratio = backward_error_ratio(
        lambda v: tiny_eye_scale * v, perturbed, b_vec, norm_a=tiny_eye_scale
    )
    assert math.isfinite(tiny_perturbed_ratio)
    assert tiny_perturbed_ratio >= THRESHOLD

    # Positive control near float64 max: x_mant_l1 * norm_a would overflow to inf without frexp.
    huge_norm_a = 1.0e308
    small_x = np.full(50, 1.0e-308, dtype=np.float64)
    unit_b = huge_norm_a * small_x
    perturbed_small_x = small_x * (1.0 + 1.0e3 * unit_roundoff(np.float64))
    huge_a_ratio = backward_error_ratio(
        lambda v: huge_norm_a * v, perturbed_small_x, unit_b, norm_a=huge_norm_a
    )
    assert math.isfinite(huge_a_ratio)
    assert huge_a_ratio >= THRESHOLD
