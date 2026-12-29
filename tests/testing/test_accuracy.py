"""``substrax.testing.accuracy`` accepts a result by its error in units of the dtype's rounding.

The ratios are LAPACK's test ratios (``TESTING/LIN/dget02.f`` and ``dget04.f``), with ``EPS`` the
unit roundoff (``INSTALL/dlamch.f``) and the threshold LAPACK's ``THRESH``. Each check has a
control that the same assertion must refuse.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from fractions import Fraction
from typing import Any

import chex
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from substrax.testing import run_python
from substrax.testing.accuracy import (
    assert_backward_error,
    assert_error_against_baseline,
    assert_forward_error,
    assert_ulp_against_reference,
    backward_error_ratio,
    forward_error_ratio,
    mixed_condition_number,
    THRESHOLD,
    unit_roundoff,
)
from substrax.testing.compiles import expect_compiles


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
    direction = np.ones_like(exact)
    error = 100.0 * condition * unit * float(np.linalg.norm(exact, np.inf))
    worse = (exact + error * direction).astype(np.float32)
    with pytest.raises(AssertionError, match="forward error"):
        assert_forward_error(worse, exact, condition=condition, what="degraded solve")


def test_forward_error_ratio_uses_dget04_infinity_norm_and_catches_one_bad_element() -> None:
    reference = np.ones(10_000, dtype=np.float64)
    one_bad = np.ones(10_000, dtype=np.float32)
    one_bad[0] = np.float32(1.0 + 83_886.0 * float(np.spacing(np.float32(1.0))))

    ratio = forward_error_ratio(one_bad, reference, condition=1.0)
    assert ratio > 1.0e5
    with pytest.raises(AssertionError, match="forward error"):
        assert_forward_error(one_bad, reference, condition=1.0, what="single corrupted element")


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
    expected = 1e-12 / (np.linalg.norm(reference, np.inf) * unit_roundoff(np.float64))
    assert forward_error_ratio(result, reference, condition=1.0) == pytest.approx(
        expected, rel=1e-3
    )


def test_unit_roundoff_accepts_complex_floating_dtypes() -> None:
    """Complex dtypes return the unit roundoff of their real component type (Higham §3.6)."""
    assert unit_roundoff(jnp.complex64) == unit_roundoff(jnp.float32)
    assert unit_roundoff(jnp.complex128) == unit_roundoff(jnp.float64)
    assert unit_roundoff(np.complex64) == unit_roundoff(np.float32)
    assert unit_roundoff(np.complex128) == unit_roundoff(np.float64)


def test_an_empty_pytree_is_refused_by_this_module_not_by_numpy() -> None:
    with pytest.raises(ValueError, match="empty pytree"):
        forward_error_ratio({}, {}, condition=2.0)
    with pytest.raises(ValueError, match="empty pytree"):
        backward_error_ratio(lambda x: x, np.ones(2), {}, norm_a=1.0)


def test_mixed_condition_number_scales_each_input_by_its_own_magnitude() -> None:
    # f(a, b, c) = a * b + c at a = 1e6, b = 1e-6, c = 1.0 evaluates to 2.0.
    # |J| |x| = |b||a| + |a||b| + 1*|c| = 1 + 1 + 1 = 3, so m(f, x) = 3 / 2 = 1.5,
    # whereas a normwise condition over stacked [a, b, c] is inflated by ||a|| / ||b|| ~ 1e6.
    assert not jax.config.read("jax_enable_x64")

    def product_plus_offset(a: jax.Array, b: jax.Array, c: jax.Array) -> jax.Array:
        return a * b + c

    a = np.array([1.0e6, -2.0e6], dtype=np.float64)
    b = np.array([1.0e-6, -0.5e-6], dtype=np.float64)
    c = np.array([1.0, 1.0], dtype=np.float64)
    kappa = mixed_condition_number(product_plus_offset, a, b, c)
    assert not jax.config.read("jax_enable_x64")
    # Differs from 3/2 only through rounding 1e-6 and -0.5e-6 to float64 and three products.
    assert abs(kappa - 1.5) <= 4.0 * float(np.finfo(np.float64).eps)

    tree_kappa = mixed_condition_number(
        lambda factors, offset: factors["a"] * factors["b"] + offset,
        {"a": a, "b": b},
        c,
    )
    assert tree_kappa == kappa


def test_mixed_condition_number_gates_multi_input_float32_closed_form() -> None:
    rng = np.random.default_rng(7)
    x0_32 = rng.standard_normal((4, 3)).astype(np.float32) * np.float32(5.0)
    eps_32 = rng.standard_normal((4, 3)).astype(np.float32)
    sa_32 = np.array([0.99, 0.75, 0.35, 0.08], dtype=np.float32)[:, None]
    som_32 = np.sqrt(np.float32(1.0) - sa_32 * sa_32).astype(np.float32)

    def recover_x0(x0: jax.Array, eps: jax.Array, sa: jax.Array, som: jax.Array) -> jax.Array:
        xt = sa * x0 + som * eps
        vt = sa * eps - som * x0
        return sa * xt - som * vt

    out_32 = recover_x0(
        jax.numpy.asarray(x0_32),
        jax.numpy.asarray(eps_32),
        jax.numpy.asarray(sa_32),
        jax.numpy.asarray(som_32),
    )
    with jax.enable_x64(True):
        inputs_64 = (
            jax.numpy.asarray(x0_32, dtype=jax.numpy.float64),
            jax.numpy.asarray(eps_32, dtype=jax.numpy.float64),
            jax.numpy.asarray(sa_32, dtype=jax.numpy.float64),
            jax.numpy.asarray(som_32, dtype=jax.numpy.float64),
        )
        ref_64 = recover_x0(*inputs_64)
    kappa = mixed_condition_number(recover_x0, *inputs_64)
    assert_forward_error(out_32, ref_64, condition=kappa, what="orthogonal v-prediction round-trip")

    # Constant non-zero map has zero Jacobian; rounding of the output alone floors condition at 1.
    const_kappa = mixed_condition_number(lambda x: jax.numpy.ones_like(x) * 3.0, np.array([2.0]))
    assert const_kappa == 1.0


@pytest.mark.parametrize(
    ("call", "error"),
    [
        (lambda: mixed_condition_number(lambda: jax.numpy.ones(2)), ValueError),
        (lambda: mixed_condition_number(lambda x: x, {}), ValueError),
        (
            lambda: mixed_condition_number(lambda x: x, np.ones(2, dtype=np.int32)),
            TypeError,
        ),
        (
            lambda: mixed_condition_number(jax.numpy.zeros_like, np.ones(2)),
            ValueError,
        ),
        (
            lambda: mixed_condition_number(lambda _: {}, np.ones(2)),
            ValueError,
        ),
        (
            lambda: mixed_condition_number(
                lambda x: jax.numpy.ones_like(x, dtype=jax.numpy.int32),
                np.ones(2),
            ),
            TypeError,
        ),
        (
            lambda: mixed_condition_number(lambda x: x, np.array([np.nan, 1.0])),
            ValueError,
        ),
        (
            lambda: mixed_condition_number(lambda x: x * np.nan, np.ones(2)),
            ValueError,
        ),
        (
            lambda: mixed_condition_number(
                lambda x: 1.0 + jax.numpy.sqrt(x),
                np.array([0.0, 1.0]),
            ),
            ValueError,
        ),
        (
            lambda: mixed_condition_number(
                lambda x: jax.numpy.sum(jax.numpy.where(x > 0.0, x, jax.numpy.sqrt(x - 2.0))),
                np.array([1.0, 2.5]),
            ),
            ValueError,
        ),
        (
            lambda: mixed_condition_number(
                lambda d: d["a"] * d["n"],
                {"a": np.array([1.0]), "n": np.array([2], dtype=np.int32)},
            ),
            TypeError,
        ),
        (
            lambda: mixed_condition_number(
                lambda d: jax.numpy.where(d["flag"], d["a"], 0.0),
                {"a": np.array([1.0]), "flag": np.array([True])},
            ),
            TypeError,
        ),
    ],
    ids=[
        "no inputs",
        "empty input pytree",
        "integer input",
        "zero function value",
        "empty output pytree",
        "integer output",
        "nan input",
        "nan output",
        "infinite jacobian",
        "nan jacobian from dead masked branch",
        "mixed float and integer pytree leaf",
        "mixed float and bool pytree leaf",
    ],
)
def test_mixed_condition_number_refuses_undefined_inputs_and_zero_values(
    call: Callable[[], object], error: type[Exception]
) -> None:
    with pytest.raises(error):
        call()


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


def test_forward_error_ratio_evaluates_each_leaf_at_its_own_scale_and_roundoff() -> None:
    # A large leaf must not dilute a bad small leaf, and a float32 leaf beside a float64 leaf
    # must be judged in float32's unit roundoff rather than float64's.
    x_tree = {"big": np.float32(1.0e6), "small": np.float32(1.5)}
    ref_tree = {"big": np.float64(1.0e6), "small": np.float64(1.0)}
    solo_small = forward_error_ratio(x_tree["small"], ref_tree["small"], condition=1.0)
    assert forward_error_ratio(x_tree, ref_tree, condition=1.0) == solo_small
    assert solo_small > 1.0e6
    with pytest.raises(AssertionError, match="forward error"):
        assert_forward_error(x_tree, ref_tree, condition=1.0, what="diluted small leaf")

    u32 = unit_roundoff(np.float32)
    mixed_x = {
        "f32": np.array([1.0 + 2.0 * u32], dtype=np.float32),
        "f64": np.array([1.0], dtype=np.float64),
    }
    mixed_ref = {
        "f32": np.array([1.0], dtype=np.float64),
        "f64": np.array([1.0], dtype=np.float64),
    }
    assert forward_error_ratio(mixed_x, mixed_ref, condition=1.0) == 2.0
    assert_forward_error(mixed_x, mixed_ref, condition=1.0, what="mixed float32 and float64 leaves")

    # Separating disparate-scale columns into tuple leaves checks each column against its own norm.
    col0_ref = np.full(4, 1.0e6, dtype=np.float64)
    col1_ref = np.ones(4, dtype=np.float64)
    col0_32 = col0_ref.astype(np.float32)
    col1_32 = (col1_ref + 1.0e-3).astype(np.float32)
    assert forward_error_ratio((col0_32, col1_32), (col0_ref, col1_ref), condition=1.0) > 1.0e3
    with pytest.raises(AssertionError, match="forward error"):
        assert_forward_error(
            (col0_32, col1_32),
            (col0_ref, col1_ref),
            condition=1.0,
            what="per-column tuple leaves",
        )


def test_per_leaf_mixed_condition_number_and_unstable_formula_negative_control() -> None:
    def multi_scale_map(x: jax.Array, y: jax.Array) -> dict[str, jax.Array]:
        return {
            "big": 1.0e6 * x,
            "small": 1.0e3 * x - 999.0 * y,
        }

    x64 = np.array([1.0, 1.0], dtype=np.float64)
    y64 = np.array([1.0, 1.0], dtype=np.float64)
    kappas = mixed_condition_number(multi_scale_map, x64, y64)
    assert isinstance(kappas, dict)
    assert kappas["big"] == pytest.approx(1.0, abs=1e-12)
    assert kappas["small"] == pytest.approx(1999.0, abs=1e-10)

    x32 = np.array([1.0 + 1.0e-7, 1.0], dtype=np.float32)
    y32 = np.array([1.0, 1.0], dtype=np.float32)
    out_32 = multi_scale_map(jax.numpy.asarray(x32), jax.numpy.asarray(y32))
    with jax.enable_x64(True):
        out_64 = multi_scale_map(
            jax.numpy.asarray(x32, dtype=jax.numpy.float64),
            jax.numpy.asarray(y32, dtype=jax.numpy.float64),
        )
    assert_forward_error(out_32, out_64, condition=kappas, what="per-leaf conditioned multi-scale")

    # Negative control: f(a, b) = a has mixed_condition_number == 1, so an unstable float32
    # implementation (a + b) - b that cancels 20 bits when b >> a must fail assert_forward_error.
    a_val = np.array([1.0 / 3.0], dtype=np.float32)
    b_val = np.array([1.0e6], dtype=np.float32)
    unstable_32 = (jax.numpy.asarray(a_val) + jax.numpy.asarray(b_val)) - jax.numpy.asarray(b_val)
    kappa_exact = mixed_condition_number(
        lambda a, _b: a,
        a_val.astype(np.float64),
        b_val.astype(np.float64),
    )
    assert kappa_exact == 1.0
    with pytest.raises(AssertionError, match="above the threshold"):
        assert_forward_error(
            unstable_32,
            a_val.astype(np.float64),
            condition=kappa_exact,
            what="catastrophically cancelling evaluation",
        )


def test_mixed_condition_number_refuses_downcast_outputs_and_nan_jacobians_at_all_widths() -> None:
    with pytest.raises(TypeError, match="preserve float64 precision"):
        mixed_condition_number(
            lambda x: (
                (x.astype(jax.numpy.float32) + jax.numpy.float32(1e4)) - jax.numpy.float32(1e4)
            ),
            np.array([1.0 / 3.0], dtype=np.float64),
        )

    # Dead masked branches with NaN reverse-mode derivatives must be refused whether output width
    # is narrower than, equal to, or wider than the input width.
    x_in = np.array([1.0, 2.5], dtype=np.float64)
    for fn in (
        lambda x: jax.numpy.sum(jax.numpy.where(x > 0.0, x, jax.numpy.sqrt(x - 2.0))),
        lambda x: jax.numpy.where(x > 0.0, x + 1.0, jax.numpy.sqrt(x - 2.0)),
        lambda x: jax.numpy.concatenate(
            [jax.numpy.where(x > 0.0, x + 1.0, jax.numpy.sqrt(x - 2.0)), x[:1]]
        ),
    ):
        with pytest.raises(ValueError, match="finite Jacobian"):
            mixed_condition_number(fn, x_in)

    with pytest.raises(ValueError, match="zero-size leaf"):
        mixed_condition_number(lambda _: jax.numpy.zeros(0, dtype=jax.numpy.float64), x_in)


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


def test_structure_and_condition_mismatches_are_refused() -> None:
    with pytest.raises(ValueError, match="pytree structure"):
        forward_error_ratio({"a": np.ones(2)}, {"b": np.ones(2)}, condition=1.0)
    with pytest.raises(ValueError, match="pytree structure"):
        forward_error_ratio([np.ones(2)], (np.ones(2),), condition=1.0)
    with pytest.raises(ValueError, match="differ in shape"):
        forward_error_ratio(np.ones((3, 1)), np.ones(3), condition=1.0)
    with pytest.raises(ValueError, match="condition pytree structure"):
        forward_error_ratio({"a": np.ones(2)}, {"a": np.ones(2)}, condition={"b": 1.0})
    with pytest.raises(TypeError, match="bool"):
        forward_error_ratio(np.ones(2), np.ones(2), condition=True)
    with pytest.raises(TypeError, match="real scalar"):
        forward_error_ratio(np.ones(2), np.ones(2), condition=np.ones(2))
    with pytest.raises(ValueError, match="zero-size leaf"):
        forward_error_ratio(np.zeros(0), np.zeros(0), condition=1.0)
    with pytest.raises(AssertionError, match=r"condition 1\.\.10"):
        assert_forward_error(
            {"a": np.float32(2.0), "b": np.float32(1.0)},
            {"a": np.float64(1.0), "b": np.float64(1.0)},
            condition={"a": 1.0, "b": 10.0},
            what="ranged condition failure",
        )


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


def test_partial_zero_leaves_follow_dget04_and_all_zero_trees_are_refused() -> None:
    exact_tree = {
        "w": np.ones(3, dtype=np.float64),
        "b": np.zeros(2, dtype=np.float64),
    }
    computed_exact = {
        "w": np.ones(3, dtype=np.float32),
        "b": np.zeros(2, dtype=np.float32),
    }
    assert forward_error_ratio(computed_exact, exact_tree, condition=1.0) == 0.0
    assert_forward_error(computed_exact, exact_tree, condition=1.0, what="zero bias leaf")

    computed_nonzero_bias = {
        "w": np.ones(3, dtype=np.float32),
        "b": np.array([0.0, 1.0e-30], dtype=np.float32),
    }
    expected_zero_leaf_penalty = 1.0 / unit_roundoff(np.float32)
    assert (
        forward_error_ratio(computed_nonzero_bias, exact_tree, condition=5.0)
        == expected_zero_leaf_penalty
    )
    with pytest.raises(AssertionError, match="above the threshold"):
        assert_forward_error(
            computed_nonzero_bias,
            exact_tree,
            condition=5.0,
            what="perturbed zero bias leaf",
        )

    computed_nan_bias = {
        "w": np.ones(3, dtype=np.float32),
        "b": np.array([0.0, np.nan], dtype=np.float32),
    }
    assert math.isnan(forward_error_ratio(computed_nan_bias, exact_tree, condition=1.0))

    with pytest.raises(ValueError, match="every reference leaf is zero"):
        forward_error_ratio(
            {"w": np.zeros(3, dtype=np.float32), "b": np.zeros(2, dtype=np.float32)},
            {"w": np.zeros(3, dtype=np.float64), "b": np.zeros(2, dtype=np.float64)},
            condition=1.0,
        )

    def decoupled_zero_leaf(w: jax.Array, b: jax.Array) -> dict[str, jax.Array]:
        return {"w_grad": 2.0 * w, "b_grad": jax.numpy.zeros_like(b)}

    kappas = mixed_condition_number(
        decoupled_zero_leaf,
        np.ones(3, dtype=np.float64),
        np.ones(2, dtype=np.float64),
    )
    assert kappas == {"w_grad": 1.0, "b_grad": 1.0}
    assert_forward_error(
        {"w_grad": np.full(3, 2.0, dtype=np.float32), "b_grad": np.zeros(2, dtype=np.float32)},
        {"w_grad": np.full(3, 2.0, dtype=np.float64), "b_grad": np.zeros(2, dtype=np.float64)},
        condition=kappas,
        what="paired zero output leaf",
    )

    # Disparate unused large input beside tiny active output must not form 0.0 * inf = NaN
    # or underflow the active sensitivity term to 1.0 when the true condition exceeds 1.
    tiny_kappa = mixed_condition_number(
        lambda _unused_big, tiny_active: tiny_active,
        np.array([1.0e100], dtype=np.float64),
        np.array([1.0e-250], dtype=np.float64),
    )
    assert tiny_kappa == 1.0
    shifted_tiny_kappa = mixed_condition_number(
        lambda _unused_big, tiny_active: tiny_active - 0.999e-250,
        np.array([1.0e100], dtype=np.float64),
        np.array([1.0e-250], dtype=np.float64),
    )
    assert math.isclose(shifted_tiny_kappa, 1000.0, rel_tol=1e-12)
    with pytest.raises(ValueError, match="infinite at a zero output leaf"):
        mixed_condition_number(
            lambda unused_big, tiny_active: {
                "keep": unused_big,
                "zero_tiny": tiny_active - 1.0e-250,
            },
            np.array([1.0e100], dtype=np.float64),
            np.array([1.0e-250], dtype=np.float64),
        )

    # Zero output leaf by cancellation with non-zero sensitivity has infinite relative condition.
    with pytest.raises(ValueError, match="infinite at a zero output leaf"):
        mixed_condition_number(
            lambda r: {"r": r, "sum": jax.numpy.sum(r)},
            np.array([1.0, -1.0], dtype=np.float64),
        )
    with pytest.raises(ValueError, match="every output leaf is zero"):
        mixed_condition_number(
            lambda x: {"a": jax.numpy.zeros_like(x), "b": jax.numpy.zeros_like(x)},
            np.ones(2, dtype=np.float64),
        )
    with pytest.raises(ValueError, match="overflowed float64"):
        mixed_condition_number(
            lambda x, y: (x - y) + 1.0e-200,
            np.array([1.0e200], dtype=np.float64),
            np.array([1.0e200], dtype=np.float64),
        )


def test_mixed_condition_number_row_blocks_match_dense() -> None:
    """Chunked row reduction matches dense kappa within the derived sum rounding bound."""
    rng = np.random.default_rng(0)
    xs = [rng.standard_normal((8, 72)) for _ in range(3)]

    def soup(a: jax.Array, b: jax.Array, c: jax.Array) -> jax.Array:
        return 0.2 * a + 0.5 * b + 0.3 * c

    u = unit_roundoff(np.float64)
    n = 3 * 8 * 72
    bound = 2.0 * ((1.0 + u) ** (n + 1) - 1.0)
    dense = mixed_condition_number(soup, *xs)
    for batch_size in (1, 7, 64, None):
        kappa = mixed_condition_number(soup, *xs, batch_size=batch_size)
        assert abs(kappa - dense) <= bound * dense

    # Also verify multi-leaf pytree output, disparate scales, and single-compile guarantee.
    def multi_leaf(w: jax.Array, b: jax.Array) -> dict[str, jax.Array]:
        return {"scaled": 3.0 * w + b, "zero": jax.numpy.zeros_like(b)}

    w_in = rng.standard_normal(11)
    b_in = rng.standard_normal(11)
    ref_tree = mixed_condition_number(multi_leaf, w_in, b_in)
    chunk_tree = mixed_condition_number(multi_leaf, w_in, b_in, batch_size=7)
    assert isinstance(ref_tree, dict)
    assert isinstance(chunk_tree, dict)
    u_tree_bound = 2.0 * ((1.0 + u) ** (22 + 1) - 1.0)
    assert abs(chunk_tree["scaled"] - ref_tree["scaled"]) <= u_tree_bound * ref_tree["scaled"]
    assert chunk_tree["zero"] == 1.0

    # Refusal cases still fire under chunked batch_size=7.
    with pytest.raises(ValueError, match="finite Jacobian"):
        mixed_condition_number(
            lambda x: 1.0 + jax.numpy.sqrt(x),
            np.array([0.0, 1.0]),
            batch_size=7,
        )
    with pytest.raises(ValueError, match="batch_size"):
        mixed_condition_number(soup, *xs, batch_size=0)
    with pytest.raises(TypeError, match="batch_size"):
        mixed_condition_number(soup, *xs, batch_size=True)  # type: ignore[arg-type]

    # Single jitted program per call (warm the jit-internal helpers on another call first?
    # mixed_condition_number defines row_terms per call, so each call compiles exactly once).
    with expect_compiles(1):
        mixed_condition_number(soup, *xs, batch_size=64)


def test_mixed_condition_number_never_holds_the_dense_jacobian() -> None:
    """Chunked row reduction stays below one dense float64 Jacobian; unchunked exceeds it."""
    program = """
import os
import resource
import sys
from pathlib import Path
import jax.numpy as jnp
import numpy as np
from substrax.testing import report
from substrax.testing.accuracy import mixed_condition_number


def _peak_kib() -> float:
    if sys.platform == "linux":
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) < 3 or parts[2] != "kB":
                    raise RuntimeError(f"unexpected VmHWM line: {line!r}")
                return float(parts[1])
        raise RuntimeError("VmHWM not found in /proc/self/status")
    if sys.platform == "darwin":
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    raise RuntimeError(f"unsupported platform for peak RSS measurement: {sys.platform}")


batch_size_env = os.environ["SUBSTRAX_TEST_BATCH_SIZE"]
batch_size = None if batch_size_env == "None" else int(batch_size_env)
rng = np.random.default_rng(0)
xs = [jnp.asarray(rng.standard_normal((16, 144)), jnp.float32) for _ in range(3)]
base = _peak_kib()
mixed_condition_number(lambda a, b, d: 0.2 * a + 0.5 * b + 0.3 * d, *xs, batch_size=batch_size)
report({"rise_kib": _peak_kib() - base})
"""
    dense_jacobian_kib = 2304 * 6912 * 8 / 1024

    chunked_rise = (
        run_python(program, env={"SUBSTRAX_TEST_BATCH_SIZE": "64"}, timeout=300.0)
        .check()
        .report_as(dict[str, float])["rise_kib"]
    )
    assert chunked_rise < dense_jacobian_kib

    # Positive control: mapping all 2304 rows at once materializes the dense Jacobian.
    unchunked_rise = (
        run_python(program, env={"SUBSTRAX_TEST_BATCH_SIZE": "None"}, timeout=300.0)
        .check()
        .report_as(dict[str, float])["rise_kib"]
    )
    assert unchunked_rise > dense_jacobian_kib


def test_mixed_condition_number_preserves_subnormal_sensitivity() -> None:
    """Subnormal inputs and subnormal Jacobian entries retain full sensitivity."""
    u = unit_roundoff(np.float64)
    # Higham (2002, Lemma 3.1) gamma_n = n*u / (1 - n*u) for scaled dot reduction + ratio.
    rel_2 = 2.0 * (3.0 * u / (1.0 - 3.0 * u)) + 4.0 * u
    rel_4 = 2.0 * (5.0 * u / (1.0 - 5.0 * u)) + 4.0 * u

    def _sub_x_fn(x: jax.Array) -> jax.Array:
        return 1.0e300 * x[0] - 1.0e-10 * x[1]

    def _sub_j_fn(x: jax.Array) -> jax.Array:
        return 1.0e-310 * x[0] - 0.5e-10 * x[1]

    sub_x_in = np.array([1.0e-310, 0.5], dtype=np.float64)
    sub_j_in = np.array([1.0e300, 1.0], dtype=np.float64)
    sub_vec = np.array([3.0e-310, 5.0e-320, 2.0e-308, 1.0], dtype=np.float64)

    num_sub_x = Fraction(1.0e300) * Fraction(1.0e-310) + Fraction(1.0e-10) * Fraction(0.5)
    num_sub_j = Fraction(1.0e-310) * Fraction(1.0e300) + Fraction(0.5e-10) * Fraction(1.0)
    sub_sum_exact = Fraction(1.0e305) * (
        Fraction(3.0e-310) + Fraction(5.0e-320) + Fraction(2.0e-308)
    )
    half_scaled = 0.5 * float(sub_sum_exact)

    def _multi_sub_fn(x: jax.Array) -> jax.Array:
        return jax.numpy.sum(x[:3]) * 1.0e305 - half_scaled * x[3]

    def _add_sub_fn(x: jax.Array) -> jax.Array:
        return jax.numpy.sum(x[:3]) * 1.0e305 + x[3]

    with jax.enable_x64(True):
        f_sub_x = abs(float(_sub_x_fn(jax.numpy.asarray(sub_x_in, dtype=jax.numpy.float64))))
        f_sub_j = abs(float(_sub_j_fn(jax.numpy.asarray(sub_j_in, dtype=jax.numpy.float64))))
        f_multi = abs(float(_multi_sub_fn(jax.numpy.asarray(sub_vec, dtype=jax.numpy.float64))))
        f_add = abs(float(_add_sub_fn(jax.numpy.asarray(sub_vec, dtype=jax.numpy.float64))))

    ref_sub_x = float(num_sub_x / Fraction(f_sub_x))
    ref_sub_j = float(num_sub_j / Fraction(f_sub_j))
    ref_multi = float((sub_sum_exact + Fraction(half_scaled)) / Fraction(f_multi))
    ref_add = float((sub_sum_exact + Fraction(1.0)) / Fraction(f_add))

    for batch_size in (None, 1):
        # Subnormal x[0] = 1e-310 with normal J[0] = 1e300.
        k_subnormal_x = mixed_condition_number(_sub_x_fn, sub_x_in, batch_size=batch_size)
        assert abs(k_subnormal_x - ref_sub_x) <= rel_2 * ref_sub_x

        # Subnormal J[0] = 1e-310 with normal x[0] = 1e300.
        k_subnormal_j = mixed_condition_number(_sub_j_fn, sub_j_in, batch_size=batch_size)
        assert abs(k_subnormal_j - ref_sub_j) <= rel_2 * ref_sub_j

        # Multiple subnormal inputs across decades (1e-320 .. 2e-308).
        k_multi_sub = mixed_condition_number(_multi_sub_fn, sub_vec, batch_size=batch_size)
        assert abs(k_multi_sub - ref_multi) <= rel_4 * ref_multi

        # Additive form (1.002030000000005 on CPU FTZ; 1.0 on gradual-underflow backends).
        k_add = mixed_condition_number(_add_sub_fn, sub_vec, batch_size=batch_size)
        assert abs(k_add - ref_add) <= rel_4 * ref_add
        if jax.default_backend() == "cpu":
            ref_cpu = float(sub_sum_exact + Fraction(1.0))
            assert abs(k_add - ref_cpu) <= rel_4 * ref_cpu


@pytest.mark.parametrize("scalar_dtype", [jnp.bfloat16, jnp.float16, jnp.float32, jnp.float64])
def test_ulp_against_reference_handles_zero_dim_scalars_for_every_dtype(
    scalar_dtype: Any,
) -> None:
    """Scalar leaves (including bfloat16, google-deepmind/chex#475) work in ULP checks."""
    with jax.enable_x64(scalar_dtype == jnp.float64):
        exact = jnp.asarray(100.0, dtype=scalar_dtype)
        ref = np.float64(100.0)
        assert_ulp_against_reference(exact, ref, max_ulp=0, what=f"scalar {scalar_dtype} exact")

        # 2 ULPs above 100.0 is refused at max_ulp=1 and accepted at max_ulp=2.
        one_ulp = float(np.spacing(np.asarray(exact)))
        two_ulps = jnp.asarray(100.0 + 2.0 * one_ulp, dtype=scalar_dtype)
        with pytest.raises(AssertionError, match="scalar"):
            assert_ulp_against_reference(two_ulps, ref, max_ulp=1, what=f"scalar {scalar_dtype}")
        assert_ulp_against_reference(two_ulps, ref, max_ulp=2, what=f"scalar {scalar_dtype} 2ulp")


def test_bfloat16_accumulation_defect_and_90_vs_100_caught_by_ulp_and_baseline() -> None:
    """Low-precision accumulation drift that passes THRESHOLD=30 fails ULP and baseline checks."""
    # 90 vs 100 in bfloat16: forward_error_ratio = 25.6 < 30, refused by ULP=0 and baseline.
    bad_90 = jnp.asarray(90.0, dtype=jnp.bfloat16)
    good_100 = jnp.asarray(100.0, dtype=jnp.bfloat16)
    ref_100 = np.float64(100.0)
    assert forward_error_ratio(bad_90, ref_100, condition=1.0) < THRESHOLD
    assert_forward_error(bad_90, ref_100, condition=1.0, what="90 vs 100 under THRESHOLD")
    with pytest.raises(AssertionError, match="90 vs 100"):
        assert_ulp_against_reference(bad_90, ref_100, max_ulp=0, what="90 vs 100 ULP")
    with pytest.raises(AssertionError, match="90 vs 100"):
        assert_error_against_baseline(
            bad_90, good_100, ref_100, factor=2.0, what="90 vs 100 baseline"
        )
    assert_ulp_against_reference(good_100, ref_100, max_ulp=0, what="100 exact ULP")
    assert_error_against_baseline(good_100, good_100, ref_100, factor=2.0, what="100 baseline")

    # Summing n copies of 0.3 in a narrow bfloat16 lax.scan carry vs float32 carry rounded once.
    step_val = jnp.asarray(0.3, dtype=jnp.bfloat16)
    for n, expected_ratio_below_thresh in ((128, True), (256, True), (512, False)):
        xs = jnp.full((n,), step_val, dtype=jnp.bfloat16)
        narrow_sum, _ = jax.lax.scan(
            lambda c, v: (c + v, None), jnp.asarray(0.0, dtype=jnp.bfloat16), xs
        )
        wide_sum_f32, _ = jax.lax.scan(
            lambda c, v: (c + v.astype(jnp.float32), None), jnp.float32(0.0), xs
        )
        wide_sum = wide_sum_f32.astype(jnp.bfloat16)
        exact_ref = np.float64(n) * np.float64(np.asarray(step_val, dtype=np.float64))

        ratio = forward_error_ratio(narrow_sum, exact_ref, condition=1.0)
        assert (ratio < THRESHOLD) is expected_ratio_below_thresh
        with pytest.raises(AssertionError):
            assert_ulp_against_reference(narrow_sum, exact_ref, max_ulp=0, what=f"bf16 scan n={n}")
        with pytest.raises(AssertionError):
            assert_error_against_baseline(
                narrow_sum, wide_sum, exact_ref, factor=2.0, what=f"bf16 scan n={n}"
            )
        assert_ulp_against_reference(wide_sum, exact_ref, max_ulp=0, what=f"f32 carry n={n}")
        assert_error_against_baseline(
            wide_sum, wide_sum, exact_ref, factor=2.0, what=f"f32 carry n={n}"
        )


def test_assert_error_against_baseline_validation_nonfinite_and_transforms() -> None:
    """assert_error_against_baseline rejects non-finite inputs and agrees across transforms."""
    good = jnp.array([1.0, 2.0, 4.0], dtype=jnp.bfloat16)
    ref = np.array([1.0, 2.0, 4.0], dtype=np.float64)

    for bad_val in (jnp.nan, jnp.inf, -jnp.inf):
        bad_arr = jnp.array([bad_val, 2.0, 4.0], dtype=jnp.bfloat16)
        with pytest.raises(AssertionError, match="non-finite"):
            assert_error_against_baseline(bad_arr, good, ref, factor=2.0, what="bad result")
        with pytest.raises(AssertionError, match="non-finite"):
            assert_error_against_baseline(good, bad_arr, ref, factor=2.0, what="bad baseline")

    # Identical verdicts across jit, grad, vmap, and scan outputs.
    xs = jnp.full((128, 4), jnp.asarray(0.3, dtype=jnp.bfloat16))
    w = jnp.ones(4, dtype=jnp.bfloat16)
    exact_g = np.full(4, 128.0 * float(np.asarray(xs[0, 0], dtype=np.float64)), dtype=np.float64)
    good_g = jnp.asarray(exact_g, dtype=jnp.bfloat16)

    def _narrow_grad(weight: jax.Array, inp: jax.Array) -> jax.Array:
        def _loss(wt: jax.Array) -> jax.Array:
            acc, _ = jax.lax.scan(
                lambda c, row: (c + row * wt, None), jnp.zeros(4, dtype=jnp.bfloat16), inp
            )
            return jnp.sum(acc.astype(jnp.float32))

        return jax.grad(_loss)(weight)

    def _wide_grad(weight: jax.Array, inp: jax.Array) -> jax.Array:
        def _loss(wt: jax.Array) -> jax.Array:
            wt32 = wt.astype(jnp.float32)
            acc, _ = jax.lax.scan(
                lambda c, row: (c + (row * wt32.astype(jnp.bfloat16)).astype(jnp.float32), None),
                jnp.zeros(4, dtype=jnp.float32),
                inp,
            )
            return jnp.sum(acc)

        return jax.grad(_loss)(weight)

    g_bad_jit = jax.jit(_narrow_grad)(w, xs)
    g_good_jit = jax.jit(_wide_grad)(w, xs)
    with pytest.raises(AssertionError):
        assert_error_against_baseline(g_bad_jit, good_g, exact_g, factor=2.0, what="jit grad")
    assert_error_against_baseline(g_good_jit, good_g, exact_g, factor=2.0, what="jit grad")

    batch_xs = jnp.stack([xs, xs], axis=0)
    g_bad_vmap = jax.vmap(lambda b: _narrow_grad(w, b))(batch_xs)
    g_good_vmap = jax.vmap(lambda b: _wide_grad(w, b))(batch_xs)
    exact_batch = np.stack([exact_g, exact_g], axis=0)
    good_batch = jnp.stack([good_g, good_g], axis=0)
    with pytest.raises(AssertionError):
        assert_error_against_baseline(g_bad_vmap, good_batch, exact_batch, factor=2.0, what="vmap")
    assert_error_against_baseline(g_good_vmap, good_batch, exact_batch, factor=2.0, what="vmap")

    _, g_bad_scan = jax.lax.scan(lambda c, b: (c, _narrow_grad(w, b)), None, batch_xs)
    _, g_good_scan = jax.lax.scan(lambda c, b: (c, _wide_grad(w, b)), None, batch_xs)
    with pytest.raises(AssertionError):
        assert_error_against_baseline(g_bad_scan, good_batch, exact_batch, factor=2.0, what="scan")
    assert_error_against_baseline(g_good_scan, good_batch, exact_batch, factor=2.0, what="scan")


@pytest.mark.parametrize("leaf_dtype", [jnp.bfloat16, jnp.float16, jnp.float32, jnp.float64])
def test_ulp_against_reference_refuses_shape_mismatch_and_handles_mixed_narrow_pytree(
    leaf_dtype: Any,
) -> None:
    """ULP checks reject shape mismatches (including broadcastable bf16) and accept mixed trees."""
    with jax.enable_x64(leaf_dtype == jnp.float64):
        scalar = jnp.asarray(1.0, dtype=leaf_dtype)
        vec1 = jnp.ones((1,), dtype=leaf_dtype)
        vec3 = jnp.ones((3,), dtype=leaf_dtype)
        mat23 = jnp.ones((2, 3), dtype=leaf_dtype)
        ref_scalar = np.float64(1.0)
        ref_vec1 = np.ones((1,), dtype=np.float64)
        ref_vec3 = np.ones((3,), dtype=np.float64)
        ref_mat23 = np.ones((2, 3), dtype=np.float64)

        for x_bad, ref_bad in (
            (scalar, ref_vec1),
            (vec1, ref_scalar),
            (vec3, ref_mat23),
            (mat23, ref_vec3),
        ):
            with pytest.raises(ValueError, match="differ in shape"):
                assert_ulp_against_reference(x_bad, ref_bad, max_ulp=0, what="shape mismatch")

    # Mixed bfloat16 and float16 pytree must not trigger NumPy DTypePromotionError.
    mixed_x = {
        "bf16": jnp.array([1.0, 2.0], dtype=jnp.bfloat16),
        "f16": jnp.array([3.0, 4.0], dtype=jnp.float16),
    }
    mixed_ref = {
        "bf16": np.array([1.0, 2.0], dtype=np.float64),
        "f16": np.array([3.0, 4.0], dtype=np.float64),
    }
    assert_ulp_against_reference(mixed_x, mixed_ref, max_ulp=0, what="mixed narrow exact")
    mixed_nan = {
        "bf16": jnp.array([jnp.nan, 2.0], dtype=jnp.bfloat16),
        "f16": jnp.array([3.0, 4.0], dtype=jnp.float16),
    }
    with pytest.raises(AssertionError, match="NaN"):
        assert_ulp_against_reference(mixed_nan, mixed_ref, max_ulp=0, what="mixed narrow nan")


def test_assert_error_against_baseline_boundary_and_mutation_cases() -> None:
    """Every clause of the baseline bound (floor, factor, scaling, leaf loop, validators) holds."""
    ref_100 = np.float64(100.0)
    bf_100 = jnp.asarray(100.0, dtype=jnp.bfloat16)
    bf_100_5 = jnp.asarray(100.5, dtype=jnp.bfloat16)
    bf_99 = jnp.asarray(99.0, dtype=jnp.bfloat16)
    bf_98 = jnp.asarray(98.0, dtype=jnp.bfloat16)
    bf_97_5 = jnp.asarray(97.5, dtype=jnp.bfloat16)

    # Floor of 1 u: 100.5 vs exact 100 has ratio 1.28 -> accepted at factor=2, refused at factor=1.
    assert_error_against_baseline(bf_100_5, bf_100, ref_100, factor=2.0, what="floor accepted")
    with pytest.raises(AssertionError, match="floor refused"):
        assert_error_against_baseline(bf_100_5, bf_100, ref_100, factor=1.0, what="floor refused")

    # Scaling with non-exact baseline (99 vs 100): 98 is 2x baseline error (accepted), 97.5 refused.
    assert_error_against_baseline(bf_98, bf_99, ref_100, factor=2.0, what="2x baseline accepted")
    with pytest.raises(AssertionError, match="2x baseline refused"):
        assert_error_against_baseline(
            bf_97_5, bf_99, ref_100, factor=2.0, what="2x baseline refused"
        )

    # Multi-leaf pytree: failure on the second leaf is caught.
    bf_1 = jnp.asarray(1.0, dtype=jnp.bfloat16)
    bf_90 = jnp.asarray(90.0, dtype=jnp.bfloat16)
    with pytest.raises(AssertionError, match="leaf 1"):
        assert_error_against_baseline(
            (bf_1, bf_90),
            (bf_1, bf_100),
            (np.float64(1.0), ref_100),
            factor=2.0,
            what="second leaf refused",
        )

    # Dtype mismatch between result and baseline raises TypeError.
    with pytest.raises(TypeError, match="must match result dtype"):
        assert_error_against_baseline(
            bf_1, jnp.asarray(1.0, dtype=jnp.float32), np.float64(1.0), factor=2.0, what="dtype"
        )

    # Non-positive or non-finite factor raises ValueError.
    for bad_factor in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="finite and positive"):
            assert_error_against_baseline(
                bf_1, bf_1, np.float64(1.0), factor=bad_factor, what="bad factor"
            )


def test_ulp_against_reference_refuses_empty_pytrees_and_zero_size_leaves() -> None:
    """Empty pytrees and zero-size array leaves raise ValueError in ULP comparisons."""
    for empty in ({}, (), None):
        with pytest.raises(ValueError, match="empty pytree"):
            assert_ulp_against_reference(empty, empty, max_ulp=0, what="empty pytree")

    for leaf_dtype in (jnp.bfloat16, jnp.float16, jnp.float32, jnp.float64):
        with jax.enable_x64(leaf_dtype == jnp.float64):
            empty_leaf = jnp.zeros((0,), dtype=leaf_dtype)
            empty_ref = np.zeros((0,), dtype=np.float64)
            with pytest.raises(ValueError, match="zero-size leaf"):
                assert_ulp_against_reference(empty_leaf, empty_ref, max_ulp=0, what="zero-size")


_ACCURACY_CHECKS: tuple[tuple[str, Callable[[Any, Any], object]], ...] = (
    ("forward", lambda x, ref: forward_error_ratio(x, ref, condition=1.0)),
    ("backward", lambda x, ref: backward_error_ratio(lambda v: v, x, ref, norm_a=1.0)),
    (
        "baseline",
        lambda x, ref: assert_error_against_baseline(x, x, ref, factor=2.0, what="contract"),
    ),
    ("ulp", lambda x, ref: assert_ulp_against_reference(x, ref, max_ulp=0, what="contract")),
)

_INVALID_INPUT_PAIRS: tuple[tuple[str, Any, Any, type[Exception]], ...] = (
    (
        "complex_reference",
        np.array([1.0], dtype=np.float32),
        np.array([1.0 + 5.0j], dtype=np.complex128),
        TypeError,
    ),
    (
        "boolean_reference",
        np.array([1.0], dtype=np.float32),
        np.array([True]),
        TypeError,
    ),
    (
        "complex_result",
        np.array([1.0 + 0.0j], dtype=np.complex64),
        np.array([1.0], dtype=np.float64),
        TypeError,
    ),
    (
        "integer_result",
        np.array([100], dtype=np.int32),
        np.array([100.7], dtype=np.float64),
        TypeError,
    ),
    (
        "boolean_result",
        np.array([True]),
        np.array([1.0], dtype=np.float64),
        TypeError,
    ),
    (
        "shape_1_vs_3",
        np.array([1.0], dtype=np.float32),
        np.array([1.0, 1.0, 1.0], dtype=np.float64),
        ValueError,
    ),
    (
        "shape_3x1_vs_3",
        np.ones((3, 1), dtype=np.float32),
        np.ones((3,), dtype=np.float64),
        ValueError,
    ),
    (
        "scalar_vs_1d",
        np.float32(1.0),
        np.array([1.0], dtype=np.float64),
        ValueError,
    ),
    (
        "tuple_vs_list",
        (np.array([1.0], dtype=np.float32),),
        [np.array([1.0], dtype=np.float64)],
        ValueError,
    ),
    (
        "different_dict_keys",
        {"a": np.array([1.0], dtype=np.float32), "b": np.array([2.0], dtype=np.float32)},
        {"c": np.array([1.0], dtype=np.float64), "d": np.array([2.0], dtype=np.float64)},
        ValueError,
    ),
    (
        "empty_tree",
        {},
        {},
        ValueError,
    ),
    (
        "zero_size_alone",
        np.zeros((0,), dtype=np.float32),
        np.zeros((0,), dtype=np.float64),
        ValueError,
    ),
    (
        "zero_size_beside_real",
        {"a": np.array([1.0], dtype=np.float32), "b": np.zeros((0,), dtype=np.float32)},
        {"a": np.array([1.0], dtype=np.float64), "b": np.zeros((0,), dtype=np.float64)},
        ValueError,
    ),
)


@pytest.mark.parametrize(
    ("check_name", "check_fn"),
    _ACCURACY_CHECKS,
    ids=[name for name, _ in _ACCURACY_CHECKS],
)
@pytest.mark.parametrize(
    ("case_name", "x", "reference", "expected_error"),
    _INVALID_INPUT_PAIRS,
    ids=[case[0] for case in _INVALID_INPUT_PAIRS],
)
def test_all_accuracy_checks_share_invalid_input_contract(
    check_name: str,
    check_fn: Callable[[Any, Any], object],
    case_name: str,
    x: Any,
    reference: Any,
    expected_error: type[Exception],
) -> None:
    """Every accuracy check refuses mismatched structures, shapes, empty trees, and bad dtypes."""
    del check_name, case_name
    with pytest.raises(expected_error):
        check_fn(x, reference)


@pytest.mark.parametrize(
    ("check_name", "check_fn"),
    _ACCURACY_CHECKS,
    ids=[name for name, _ in _ACCURACY_CHECKS],
)
@pytest.mark.parametrize(
    ("x", "reference"),
    [
        (np.array([1.0, 2.0], dtype=np.float32), np.array([1.0, 2.0], dtype=np.float64)),
        (np.array([1.0, 2.0], dtype=np.float32), np.array([1, 2], dtype=np.int64)),
    ],
    ids=["matching_float_pair", "integer_reference_for_float_result"],
)
def test_all_accuracy_checks_accept_matching_and_integer_reference_pairs(
    check_name: str,
    check_fn: Callable[[Any, Any], object],
    x: Any,
    reference: Any,
) -> None:
    """Every accuracy check accepts a matching float pair and an integer reference."""
    result = check_fn(x, reference)
    if check_name in ("forward", "backward"):
        assert result == 0.0


def test_backward_error_allows_different_solution_and_rhs_pytree_structures() -> None:
    """backward_error_ratio compares apply_a(x) against b, so x and b may differ in structure."""
    solution = {"u": np.array([1.0, 2.0], dtype=np.float32), "v": np.array([3.0], dtype=np.float32)}
    rhs = (np.array([4.0], dtype=np.float64), np.array([5.0], dtype=np.float64))

    def apply_a(sol: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        return (sol["u"][:1] + sol["v"], sol["u"][1:] + sol["v"])

    assert backward_error_ratio(apply_a, solution, rhs, norm_a=2.0) == 0.0
    assert_backward_error(apply_a, solution, rhs, norm_a=2.0, what="cross-structure operator")

    # Negative control: apply_a(x) is a tuple, so a list RHS with identical values is refused.
    with pytest.raises(ValueError, match="pytree structure"):
        backward_error_ratio(apply_a, solution, list(rhs), norm_a=2.0)


def test_baseline_argument_uses_shared_input_contract() -> None:
    """assert_error_against_baseline refuses an invalid baseline with valid x and reference."""
    x = np.array([1.0, 2.0], dtype=np.float32)
    ref = np.array([1.0, 2.0], dtype=np.float64)
    with pytest.raises(ValueError, match="differ in shape"):
        assert_error_against_baseline(
            x, np.array([1.0], dtype=np.float32), ref, factor=2.0, what="bad baseline shape"
        )
    with pytest.raises(TypeError):
        assert_error_against_baseline(
            x, np.array([1, 2], dtype=np.int32), ref, factor=2.0, what="bad baseline dtype"
        )


def test_zero_size_input_leaves_are_refused_in_backward_and_mixed_condition() -> None:
    """Zero-size leaves in x or mixed_condition_number inputs raise ValueError even when unused."""
    x_with_empty = {
        "u": np.array([1.0], dtype=np.float32),
        "v": np.zeros((0,), dtype=np.float32),
    }
    with pytest.raises(ValueError, match="zero-size leaf"):
        backward_error_ratio(lambda s: s["u"], x_with_empty, np.array([1.0]), norm_a=1.0)

    with pytest.raises(ValueError, match="zero-size leaf"):
        mixed_condition_number(
            lambda x, y: jnp.sum(x) + jnp.sum(y),
            np.array([1.0], dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )
