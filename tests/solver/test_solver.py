"""Traced solver outcomes and unconverged tangent guards in ``substrax.solver``.

A result object holding a Python ``bool`` cannot be built inside ``jax.jit`` (``bool()`` on a
traced value raises ``ConcretizationTypeError``) and, if placed in static pytree metadata, compiles
a separate program per outcome. ``Status`` values travel as ``int32`` arrays across ``jit`` and
``vmap``, ``is_successful`` classifies the multi-code success set (``SUCCESS``, ``TERMINATED``,
``STALLED_SUCCESS``), and ``guard_unconverged_tangents`` poisons first- and higher-order
derivatives on unsuccessful lanes without altering primal values.
"""

from __future__ import annotations

import enum
import inspect
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from substrax.solver import (
    combine_statuses,
    guard_nonfinite_tangents,
    guard_unconverged_tangents,
    is_successful,
    message,
    nan_when_false,
    select_converged_or_fallback,
    Status,
    status as status_module,
)
from substrax.testing import TraceCounter


class TestTheStatusIsTraceable:
    """``Status`` travels across ``jit``, ``vmap``, and ``grad`` as an ``int32`` array."""

    def test_it_is_built_inside_jit(self) -> None:
        @jax.jit
        def solve(residual: jax.Array) -> jax.Array:
            return jnp.where(residual < 1e-6, Status.SUCCESS, Status.CONVERGENCE_FAILURE)

        assert int(solve(jnp.asarray(1e-9))) == Status.SUCCESS
        assert int(solve(jnp.asarray(1.0))) == Status.CONVERGENCE_FAILURE

    def test_one_compilation_serves_every_outcome(self) -> None:
        counter = TraceCounter()

        def _consume(status: jax.Array) -> jax.Array:
            return is_successful(status)

        consume = jax.jit(counter.wrap(_consume))
        with counter.expect(new_traces=1):
            for code in (Status.SUCCESS, Status.MAX_ITERS, Status.NONFINITE, Status.TERMINATED):
                consume(jnp.asarray(int(code), jnp.int32))

    def test_a_batch_carries_one_outcome_per_element(self) -> None:
        codes = jnp.asarray(
            [Status.SUCCESS, Status.MAX_ITERS, Status.TERMINATED, Status.NONFINITE], jnp.int32
        )
        outcome = jax.vmap(is_successful)(codes)
        np.testing.assert_array_equal(np.asarray(outcome), [True, False, True, False])

    def test_it_differentiates_through_a_solve_that_reports_one(self) -> None:
        def solve(x: jax.Array) -> tuple[jax.Array, jax.Array]:
            value = jnp.sum(x**2)
            status = jnp.where(value < 1.0, Status.SUCCESS, Status.MAX_ITERS)
            return value, status

        gradient, status = jax.grad(solve, has_aux=True)(jnp.asarray([3.0]))
        assert float(gradient[0]) == 6.0
        assert int(status) == Status.MAX_ITERS


class TestSuccessIsMoreThanOneCode:
    """Multi-code success classification, append-only integer stability, and composition."""

    @pytest.mark.parametrize(
        ("code", "expected"),
        [
            (Status.SUCCESS, True),
            (Status.TERMINATED, True),
            (Status.STALLED_SUCCESS, True),
            (Status.DEFAULT, False),
            (Status.MAX_ITERS, False),
            (Status.STALLED, False),
            (Status.NONFINITE, False),
            (Status.CONVERGENCE_FAILURE, False),
            (Status.LINEAR_SOLVE_FAILED, False),
            (Status.STEP_TOO_SMALL, False),
            (Status.INITIAL_FAILURE, False),
            (Status.PRIMAL_INFEASIBLE, False),
            (Status.DUAL_INFEASIBLE, False),
        ],
    )
    def test_each_code_reports_the_intended_outcome(self, code: Status, expected: bool) -> None:
        assert bool(is_successful(jnp.asarray(int(code), jnp.int32))) is expected

    def test_stalling_is_a_failure_or_a_success_depending_on_where_it_stalled(self) -> None:
        assert not bool(is_successful(jnp.asarray(int(Status.STALLED), jnp.int32)))
        assert bool(is_successful(jnp.asarray(int(Status.STALLED_SUCCESS), jnp.int32)))

    def test_an_unset_status_is_not_a_success(self) -> None:
        assert not bool(is_successful(jnp.asarray(int(Status.DEFAULT), jnp.int32)))

    def test_every_code_is_classified(self) -> None:
        for code in Status:
            assert isinstance(bool(is_successful(jnp.asarray(int(code), jnp.int32))), bool)

    def test_the_codes_are_stable(self) -> None:
        assert Status.DEFAULT == 0
        assert Status.SUCCESS == 1
        assert Status.TERMINATED == 2
        assert Status.STALLED_SUCCESS == 3
        assert Status.MAX_ITERS == 4
        assert Status.STALLED == 5
        assert Status.NONFINITE == 6
        assert Status.CONVERGENCE_FAILURE == 7
        assert Status.LINEAR_SOLVE_FAILED == 8
        assert Status.STEP_TOO_SMALL == 9
        assert Status.INITIAL_FAILURE == 10
        assert Status.PRIMAL_INFEASIBLE == 11
        assert Status.DUAL_INFEASIBLE == 12
        assert len(set(Status)) == len(list(Status))

    def test_combine_statuses_keeps_the_first_unsuccessful_outcome(self) -> None:
        first = jnp.asarray(
            [Status.SUCCESS, Status.STALLED_SUCCESS, Status.MAX_ITERS, Status.NONFINITE],
            dtype=jnp.int32,
        )
        second = jnp.asarray(
            [Status.TERMINATED, Status.LINEAR_SOLVE_FAILED, Status.SUCCESS, Status.MAX_ITERS],
            dtype=jnp.int32,
        )
        combined = jax.jit(jax.vmap(combine_statuses))(first, second)
        np.testing.assert_array_equal(
            np.asarray(combined),
            [
                Status.TERMINATED,
                Status.LINEAR_SOLVE_FAILED,
                Status.MAX_ITERS,
                Status.NONFINITE,
            ],
        )

    def test_non_integer_and_out_of_range_64bit_inputs_are_refused_or_preserved(self) -> None:
        for bad in (
            2.7,
            jnp.float32(1.0),
            True,
            np.array([True, False]),
            jnp.array([True, False]),
            np.array(["1"], dtype=object),
        ):
            with pytest.raises(TypeError, match="integer"):
                is_successful(bad)  # type: ignore[arg-type]
            with pytest.raises(TypeError, match="integer"):
                combine_statuses(bad, Status.SUCCESS)  # type: ignore[arg-type]
            with pytest.raises(TypeError, match="integer"):
                combine_statuses(Status.SUCCESS, bad)  # type: ignore[arg-type]
            with pytest.raises(TypeError, match="integer"):
                message(bad)  # type: ignore[arg-type]

        # Even with x64 disabled, 64-bit host integers outside int32 range never wrap to SUCCESS:
        host_wrapped = np.asarray([(1 << 32) + int(Status.SUCCESS)], dtype=np.int64)
        host_uwrapped = np.asarray([(1 << 32) + int(Status.SUCCESS)], dtype=np.uint64)
        assert not bool(is_successful(host_wrapped)[0])
        assert not bool(is_successful(host_uwrapped)[0])
        big_obj = np.array([(1 << 80) + int(Status.SUCCESS)], dtype=object)
        assert not bool(is_successful((1 << 80) + int(Status.SUCCESS)))
        assert not bool(is_successful(big_obj)[0])
        with pytest.raises(ValueError, match="unknown solver status code"):
            message((1 << 80) + int(Status.SUCCESS))
        with pytest.raises(ValueError, match="unknown solver status code"):
            message(big_obj)

        with jax.enable_x64(True):
            wrapped_candidate = jnp.asarray((1 << 32) + int(Status.SUCCESS), dtype=jnp.int64)
            assert not bool(is_successful(wrapped_candidate))
            assert not bool(jax.jit(is_successful)(wrapped_candidate))
            kept = combine_statuses(wrapped_candidate, jnp.asarray(Status.SUCCESS, dtype=jnp.int64))
            assert int(kept) == (1 << 32) + int(Status.SUCCESS)
            with pytest.raises(ValueError, match="unknown solver status code"):
                message(wrapped_candidate)


class TestTheMessageIsHostSide:
    """Human-readable text is rendered on the host boundary."""

    def test_a_scalar_status_reads_as_one_message(self) -> None:
        assert isinstance(message(jnp.asarray(int(Status.MAX_ITERS), jnp.int32)), str)
        assert message(jnp.asarray(int(Status.SUCCESS), jnp.int32)) == ""

    def test_a_batch_reads_as_one_message_per_element(self) -> None:
        codes = jnp.asarray([Status.SUCCESS, Status.NONFINITE], jnp.int32)
        rendered = message(codes)
        assert isinstance(rendered, list)
        assert len(rendered) == 2
        assert rendered[0] == ""
        assert "finite" in rendered[1].lower()

    def test_every_code_has_a_message_and_unknown_codes_raise(self) -> None:
        for code in Status:
            assert isinstance(message(jnp.asarray(int(code), jnp.int32)), str)
        with pytest.raises(ValueError, match="unknown solver status code"):
            message(jnp.asarray(999, jnp.int32))


class TestWhatIsDeliberatelyAbsent:
    """No host clock or non-array state in the traced status module."""

    def test_the_status_module_reads_no_clock(self) -> None:
        source = inspect.getsource(status_module)
        assert "import time" not in source
        assert "perf_counter" not in source
        assert "monotonic" not in source

    def test_status_is_an_int_enum_so_the_value_is_what_travels(self) -> None:
        assert issubclass(Status, enum.IntEnum)
        assert isinstance(int(Status.SUCCESS), int)


class TestGuardUnconvergedTangents:
    """``guard_unconverged_tangents`` preserves primals and poisons failed derivatives."""

    @pytest.mark.parametrize("ok_code", [Status.SUCCESS, Status.TERMINATED, Status.STALLED_SUCCESS])
    def test_successful_codes_preserve_first_and_second_order_derivatives(
        self, ok_code: Status
    ) -> None:
        status = jnp.asarray(int(ok_code), dtype=jnp.int32)

        def solved_cube(x: jax.Array) -> jax.Array:
            return guard_unconverged_tangents(x**3, is_successful(status))

        x0 = jnp.array([2.0, -3.0], dtype=jnp.float32)
        # Small integer powers and derivatives of [2.0, -3.0] are exact in IEEE-754 float32.
        np.testing.assert_array_equal(
            np.asarray(solved_cube(x0)), np.array([8.0, -27.0], dtype=np.float32)
        )
        np.testing.assert_array_equal(
            np.asarray(jax.jacfwd(solved_cube)(x0)),
            np.diag(np.array([12.0, 27.0], dtype=np.float32)),
        )
        np.testing.assert_array_equal(
            np.asarray(jax.jacrev(solved_cube)(x0)),
            np.diag(np.array([12.0, 27.0], dtype=np.float32)),
        )
        hess = jax.hessian(lambda v: jnp.sum(solved_cube(v)))(x0)
        np.testing.assert_array_equal(
            np.asarray(hess),
            np.diag(np.array([12.0, -18.0], dtype=np.float32)),
        )

    @pytest.mark.parametrize("fail_code", [Status.DEFAULT, Status.MAX_ITERS, Status.NONFINITE])
    def test_unsuccessful_codes_keep_primal_and_poison_first_and_second_order_tangents(
        self, fail_code: Status
    ) -> None:
        status = jnp.asarray(int(fail_code), dtype=jnp.int32)

        def failed_cube(x: jax.Array) -> jax.Array:
            return guard_unconverged_tangents(x**3, is_successful(status))

        x0 = jnp.array([2.0, -3.0], dtype=jnp.float32)
        np.testing.assert_array_equal(
            np.asarray(failed_cube(x0)), np.array([8.0, -27.0], dtype=np.float32)
        )
        _, jvp_out = jax.jvp(failed_cube, (x0,), (jnp.ones_like(x0),))
        assert bool(jnp.all(jnp.isnan(jvp_out)))
        assert bool(jnp.all(jnp.isnan(jax.grad(lambda v: jnp.sum(failed_cube(v)))(x0))))
        assert bool(jnp.all(jnp.isnan(jax.jacfwd(failed_cube)(x0))))
        assert bool(jnp.all(jnp.isnan(jax.jacrev(failed_cube)(x0))))
        assert bool(jnp.all(jnp.isnan(jax.hessian(lambda v: jnp.sum(failed_cube(v)))(x0))))

    def test_vmap_and_jit_isolate_failed_lanes_in_one_compiled_program(self) -> None:
        counter = TraceCounter()

        def _lane_loss(x: jax.Array, status: jax.Array) -> jax.Array:
            sol = guard_unconverged_tangents(x**2, is_successful(status))
            return jnp.sum(sol)

        batched_grad = jax.jit(counter.wrap(jax.vmap(jax.grad(_lane_loss), in_axes=(0, 0))))
        xs = jnp.array([[3.0, -1.0], [4.0, 2.0], [5.0, 0.5]], dtype=jnp.float32)
        statuses = jnp.asarray(
            [Status.SUCCESS, Status.MAX_ITERS, Status.STALLED_SUCCESS], dtype=jnp.int32
        )
        statuses_all_ok = jnp.asarray(
            [Status.SUCCESS, Status.SUCCESS, Status.SUCCESS], dtype=jnp.int32
        )
        with counter.expect(new_traces=1):
            grads = batched_grad(xs, statuses)
            _ = batched_grad(xs, statuses_all_ok)

        np.testing.assert_array_equal(np.asarray(grads[0]), np.array([6.0, -2.0], dtype=np.float32))
        assert bool(jnp.all(jnp.isnan(grads[1])))
        np.testing.assert_array_equal(np.asarray(grads[2]), np.array([10.0, 1.0], dtype=np.float32))

    def test_non_scalar_or_non_boolean_flag_is_refused_at_trace_time(self) -> None:
        mat = jnp.ones((3, 3), dtype=jnp.float32)
        vec_flag = jnp.array([True, False, True])
        with pytest.raises(ValueError, match=r"jax\.vmap"):
            guard_unconverged_tangents(mat, vec_flag)
        with pytest.raises(ValueError, match=r"jax\.vmap"):
            jax.jit(guard_unconverged_tangents)(mat, vec_flag)
        with pytest.raises(TypeError, match="boolean"):
            guard_unconverged_tangents(jnp.ones(3), jnp.int32(1))

    def test_shared_parameter_masked_batch_loss_requires_input_double_where(self) -> None:
        theta = jnp.float32(2.0)
        scales = jnp.array([1.0, 3.0, 5.0], dtype=jnp.float32)
        statuses = jnp.asarray(
            [Status.SUCCESS, Status.STALLED_SUCCESS, Status.MAX_ITERS], dtype=jnp.int32
        )

        def output_only_masked_loss(param: jax.Array) -> jax.Array:
            def lane(scale: jax.Array, code: jax.Array) -> jax.Array:
                ok = is_successful(code)
                x_star = guard_unconverged_tangents(scale * param, ok)
                return jnp.where(ok, x_star**2, 0.0)

            return jnp.sum(jax.vmap(lane)(scales, statuses))

        def double_where_masked_loss(param: jax.Array) -> jax.Array:
            def lane(scale: jax.Array, code: jax.Array) -> jax.Array:
                ok = is_successful(code)
                param_lane = jnp.where(ok, param, jax.lax.stop_gradient(param))
                x_star = guard_unconverged_tangents(scale * param_lane, ok)
                return jnp.where(ok, x_star**2, 0.0)

            return jnp.sum(jax.vmap(lane)(scales, statuses))

        def converged_subset_reference(param: jax.Array) -> jax.Array:
            return jnp.sum((scales[:2] * param) ** 2)

        assert bool(jnp.isnan(jax.grad(output_only_masked_loss)(theta)))
        grad_double_where = jax.jit(jax.grad(double_where_masked_loss))(theta)
        grad_ref = jax.grad(converged_subset_reference)(theta)
        # Integer arithmetic 2 * (1^2 + 3^2) * 2 = 40.0 is exact in IEEE-754 float32.
        np.testing.assert_array_equal(np.asarray(grad_double_where), np.asarray(grad_ref))
        assert float(grad_double_where) == 40.0

    def test_guard_composes_inside_scan_while_loop_and_cond(self) -> None:
        def scanned(x: jax.Array, step_statuses: jax.Array) -> jax.Array:
            def step(carry: jax.Array, code: jax.Array) -> tuple[jax.Array, None]:
                nxt = guard_unconverged_tangents(2.0 * carry, is_successful(code))
                return nxt, None

            final, _ = jax.lax.scan(step, x, step_statuses)
            return jnp.sum(final)

        x0 = jnp.array([1.5, -2.0], dtype=jnp.float32)
        all_ok = jnp.asarray([Status.SUCCESS, Status.TERMINATED, Status.STALLED_SUCCESS], jnp.int32)
        one_bad = jnp.asarray([Status.SUCCESS, Status.STALLED, Status.SUCCESS], jnp.int32)
        np.testing.assert_array_equal(
            np.asarray(jax.grad(scanned)(x0, all_ok)),
            np.array([8.0, 8.0], dtype=np.float32),
        )
        assert bool(jnp.all(jnp.isnan(jax.grad(scanned)(x0, one_bad))))

        def while_guarded(x: jax.Array, final_code: jax.Array) -> jax.Array:
            init = (jnp.int32(0), x)
            _, out = jax.lax.while_loop(
                lambda state: state[0] < 2,
                lambda state: (state[0] + 1, 2.0 * state[1]),
                init,
            )
            return guard_unconverged_tangents(out, is_successful(final_code))

        np.testing.assert_array_equal(
            np.asarray(jax.jacfwd(while_guarded)(x0, jnp.int32(Status.SUCCESS))),
            np.diag(np.array([4.0, 4.0], dtype=np.float32)),
        )
        assert bool(jnp.all(jnp.isnan(jax.jacfwd(while_guarded)(x0, jnp.int32(Status.MAX_ITERS)))))

        def cond_guarded(x: jax.Array, take_ok: jax.Array) -> jax.Array:
            return jax.lax.cond(
                take_ok,
                lambda v: guard_unconverged_tangents(3.0 * v, is_successful(Status.SUCCESS)),
                lambda v: guard_unconverged_tangents(3.0 * v, is_successful(Status.MAX_ITERS)),
                x,
            )

        np.testing.assert_array_equal(
            np.asarray(jax.grad(lambda v: jnp.sum(cond_guarded(v, jnp.asarray(True))))(x0)),
            np.array([3.0, 3.0], dtype=np.float32),
        )
        assert bool(
            jnp.all(jnp.isnan(jax.grad(lambda v: jnp.sum(cond_guarded(v, jnp.asarray(False))))(x0)))
        )


class TestGuardNonfiniteTangents:
    """``guard_nonfinite_tangents`` stays linear in primals and poisons non-finite derivatives."""

    def test_primal_trace_has_no_nonlinear_reductions_and_preserves_values(self) -> None:
        vec = jnp.array([1.5, -2.0, 3.25], dtype=jnp.float32)
        jaxpr = jax.make_jaxpr(guard_nonfinite_tangents)(vec)
        prim_names = {eqn.primitive.name for eqn in jaxpr.jaxpr.eqns}
        assert "reduce_and" not in prim_names
        assert "is_finite" not in prim_names
        np.testing.assert_array_equal(np.asarray(guard_nonfinite_tangents(vec)), np.asarray(vec))

        refused = jnp.array([jnp.nan, jnp.inf, -jnp.inf], dtype=jnp.float32)
        out = guard_nonfinite_tangents(refused)
        assert bool(jnp.isnan(out[0]))
        assert bool(jnp.isposinf(out[1]))
        assert bool(jnp.isneginf(out[2]))

    @pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64, jnp.complex64, jnp.complex128])
    def test_poisons_first_and_second_order_derivatives_on_nonfinite_primals(
        self, dtype: jnp.dtype
    ) -> None:
        with jax.enable_x64(True):
            finite_x = jnp.asarray([2.0, -3.0], dtype=dtype)
            tangent = jnp.ones_like(finite_x)
            val_ok, jvp_ok = jax.jvp(
                lambda x: guard_nonfinite_tangents(x**2), (finite_x,), (tangent,)
            )
            np.testing.assert_array_equal(np.asarray(val_ok), np.asarray(finite_x**2))
            np.testing.assert_array_equal(np.asarray(jvp_ok), np.asarray(2.0 * finite_x))

            for bad_scalar in (jnp.nan, jnp.inf, -jnp.inf):
                bad_x = jnp.asarray([bad_scalar, 1.0], dtype=dtype)
                _, jvp_bad = jax.jvp(guard_nonfinite_tangents, (bad_x,), (tangent,))
                assert bool(jnp.all(jnp.isnan(jvp_bad)))

            if jnp.issubdtype(dtype, jnp.floating):
                x0 = jnp.asarray([2.0, -1.5], dtype=dtype)
                poison_offset = jnp.asarray([jnp.nan, 0.0], dtype=dtype)

                def refused_fn(x: jax.Array) -> jax.Array:
                    return jnp.sum(guard_nonfinite_tangents(x**3 + poison_offset))

                assert bool(jnp.all(jnp.isnan(jax.grad(refused_fn)(x0))))
                assert bool(jnp.all(jnp.isnan(jax.hessian(refused_fn)(x0))))

                def ok_fn(x: jax.Array) -> jax.Array:
                    return jnp.sum(guard_nonfinite_tangents(x**3))

                np.testing.assert_array_equal(
                    np.asarray(jax.grad(ok_fn)(x0)), np.asarray(3.0 * x0**2)
                )
                np.testing.assert_array_equal(
                    np.asarray(jax.hessian(ok_fn)(x0)), np.diag(np.asarray(6.0 * x0))
                )

    def test_composes_with_custom_root_linear_transpose_and_mixed_vmap(self) -> None:
        a_good = jnp.array([[2.0, 0.5], [0.0, 4.0]], dtype=jnp.float32)
        a_sing = jnp.array([[1.0, 0.0], [0.0, 0.0]], dtype=jnp.float32)
        rhs = jnp.array([1.0, 2.0], dtype=jnp.float32)
        weights = jnp.array([1.0, -1.0], dtype=jnp.float32)

        def tangent_solve(lin_op: Callable[[jax.Array], jax.Array], b_vec: jax.Array) -> jax.Array:
            def _solve(mv: Callable[[jax.Array], jax.Array], b_in: jax.Array) -> jax.Array:
                mat = jax.jacfwd(mv)(jnp.zeros_like(b_in))
                ok = jnp.abs(jnp.linalg.det(mat)) > 1e-6
                safe_mat = jnp.where(ok, mat, jnp.eye(b_in.shape[0], dtype=b_in.dtype))
                sol = jnp.linalg.solve(safe_mat, b_in)
                return jnp.where(ok, sol, jnp.full_like(b_in, jnp.nan))

            sol = jax.lax.custom_linear_solve(lin_op, b_vec, solve=_solve, transpose_solve=_solve)
            return guard_nonfinite_tangents(sol)

        def solve_root(mat: jax.Array, theta: jax.Array) -> jax.Array:
            def _forward(_f: Callable[[jax.Array], jax.Array], _x0: jax.Array) -> jax.Array:
                ok = jnp.abs(jnp.linalg.det(mat)) > 1e-6
                safe_mat = jnp.where(ok, mat, jnp.eye(theta.shape[0], dtype=theta.dtype))
                sol = jnp.linalg.solve(safe_mat, theta)
                return jnp.where(ok, sol, jnp.full_like(theta, jnp.nan))

            return jax.lax.custom_root(
                lambda y: mat @ y - theta,
                jnp.zeros_like(theta),
                _forward,
                tangent_solve,
            )

        # Exact inverse of [[2, 0.5], [0, 4]] is [[0.5, -0.0625], [0, 0.25]];
        # all entries of inv_a, inv_a^T @ weights, and inv_a^T @ inv_a are exact binary floats.
        inv_a = np.array([[0.5, -0.0625], [0.0, 0.25]], dtype=np.float32)
        expected_grad = inv_a.T @ np.asarray(weights)
        grad_val = jax.jit(jax.grad(lambda th: jnp.dot(solve_root(a_good, th), weights)))(rhs)
        np.testing.assert_array_equal(np.asarray(grad_val), expected_grad)

        jac_rev = jax.jit(jax.jacrev(lambda th: solve_root(a_good, th)))(rhs)
        jac_fwd = jax.jit(jax.jacfwd(lambda th: solve_root(a_good, th)))(rhs)
        np.testing.assert_array_equal(np.asarray(jac_rev), inv_a)
        np.testing.assert_array_equal(np.asarray(jac_fwd), inv_a)

        hess = jax.jit(jax.hessian(lambda th: 0.5 * jnp.sum(solve_root(a_good, th) ** 2)))(rhs)
        np.testing.assert_array_equal(np.asarray(hess), inv_a.T @ inv_a)

        mixed_grads = jax.jit(
            jax.vmap(lambda m, th: jax.grad(lambda t: jnp.dot(solve_root(m, t), weights))(th))
        )(jnp.stack([a_good, a_sing]), jnp.stack([rhs, rhs]))
        np.testing.assert_array_equal(np.asarray(mixed_grads[0]), expected_grad)
        assert bool(jnp.all(jnp.isnan(mixed_grads[1])))

        # Standalone refused linear solve poisons derivatives w.r.t. RHS and operator.
        assert bool(
            jnp.all(
                jnp.isnan(jax.grad(lambda b: jnp.sum(tangent_solve(lambda x: a_sing @ x, b)))(rhs))
            )
        )
        assert bool(
            jnp.all(
                jnp.isnan(
                    jax.hessian(
                        lambda b: 0.5 * jnp.sum(tangent_solve(lambda x: a_sing @ x, b) ** 2)
                    )(rhs)
                )
            )
        )


_INEXACT_DTYPES = (
    jnp.float16,
    jnp.bfloat16,
    jnp.float32,
    jnp.float64,
    jnp.complex64,
    jnp.complex128,
)


class TestDebugNansAndStrictPromotion:
    """Tangent guards and ``nan_when_false`` never materialize NaN on valid inputs."""

    @pytest.mark.parametrize("dtype", _INEXACT_DTYPES)
    def test_guards_pass_debug_nans_and_strict_promotion_across_dtypes(
        self, dtype: jnp.dtype
    ) -> None:
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            x = jnp.asarray([2.0, -3.0], dtype=dtype)
            tangent = jnp.ones_like(x)
            ok = jnp.asarray(True)

            def f_unconv(v: jax.Array) -> jax.Array:
                return guard_unconverged_tangents(v * v, ok)

            def f_nonfin(v: jax.Array) -> jax.Array:
                return guard_nonfinite_tangents(v * v)

            for fn in (f_unconv, f_nonfin):
                val_eager, jvp_eager = jax.jvp(fn, (x,), (tangent,))
                val_jit, jvp_jit = jax.jit(lambda v, t, f=fn: jax.jvp(f, (v,), (t,)))(x, tangent)
                expected_val = np.asarray([4.0, 9.0], dtype=dtype)
                expected_jvp = np.asarray([4.0, -6.0], dtype=dtype)
                np.testing.assert_array_equal(np.asarray(val_eager), expected_val)
                np.testing.assert_array_equal(np.asarray(jvp_eager), expected_jvp)
                np.testing.assert_array_equal(np.asarray(val_jit), expected_val)
                np.testing.assert_array_equal(np.asarray(jvp_jit), expected_jvp)

                if jnp.issubdtype(dtype, jnp.floating):
                    g_eager = jax.grad(lambda v, f=fn: jnp.sum(f(v)))(x)
                    g_jit = jax.jit(jax.grad(lambda v, f=fn: jnp.sum(f(v))))(x)
                    np.testing.assert_array_equal(np.asarray(g_eager), expected_jvp)
                    np.testing.assert_array_equal(np.asarray(g_jit), expected_jvp)

    @pytest.mark.parametrize("dtype", _INEXACT_DTYPES)
    def test_nan_when_false_passes_debug_nans_when_all_true_and_masks_false(
        self, dtype: jnp.dtype
    ) -> None:
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"):
            x = jnp.asarray([2.0, -3.0, 0.0], dtype=dtype)
            all_true = jnp.asarray([True, True, True])
            scalar_true = jnp.asarray(True)

            with jax.debug_nans(True):
                out_vec = nan_when_false(all_true, x)
                out_scalar = jax.jit(nan_when_false)(scalar_true, x)
                np.testing.assert_array_equal(np.asarray(out_vec), np.asarray(x))
                np.testing.assert_array_equal(np.asarray(out_scalar), np.asarray(x))
                if jnp.issubdtype(dtype, jnp.floating):
                    g = jax.jit(jax.grad(lambda v: jnp.sum(nan_when_false(all_true, v))))(x)
                    np.testing.assert_array_equal(np.asarray(g), np.ones(3, dtype=dtype))

            mixed = jnp.asarray([True, False, True])
            masked = jax.jit(nan_when_false)(mixed, x)
            assert np.asarray(masked)[0] == np.asarray(x)[0]
            assert bool(jnp.isnan(masked[1]))
            assert np.asarray(masked)[2] == np.asarray(x)[2]
            if jnp.issubdtype(dtype, jnp.floating):
                g_mixed = jax.grad(lambda v: jnp.nansum(nan_when_false(mixed, v * v)))(x)
                expected_g = np.asarray([4.0, 0.0, 0.0], dtype=dtype)
                np.testing.assert_array_equal(np.asarray(g_mixed), expected_g)

    def test_nan_when_false_refuses_invalid_dtypes(self) -> None:
        with pytest.raises(TypeError, match="boolean"):
            nan_when_false(jnp.asarray(1, dtype=jnp.int32), jnp.asarray(1.0))
        with pytest.raises(TypeError, match="inexact"):
            nan_when_false(jnp.asarray(True), jnp.asarray(1, dtype=jnp.int32))


class TestSelectConvergedOrFallback:
    """``select_converged_or_fallback`` preserves exact fallback AD without 0*NaN leakage."""

    def test_mixed_vmap_shared_parameter_and_non_inexact_leaves(self) -> None:
        counter = TraceCounter()

        def fake_solve(
            args: tuple[jax.Array, jax.Array],
        ) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
            x, offsets = args
            ok = x[0] > jnp.zeros((), dtype=x.dtype)
            sol = guard_unconverged_tangents(2.0 * x + offsets.astype(x.dtype), ok)
            return (sol, 3.0 * sol), ok

        def _batched(
            theta: jax.Array, xs: jax.Array, offsets: jax.Array, fallbacks: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            def lane(x: jax.Array, off: jax.Array, fb: jax.Array) -> tuple[jax.Array, jax.Array]:
                (s1, s2), ok = select_converged_or_fallback(
                    fake_solve,
                    (x * theta, off),
                    (fb, 0.5 * fb),
                )
                return jnp.sum(s1 + s2), ok

            totals, oks = jax.vmap(lane)(xs, offsets, fallbacks)
            return jnp.sum(totals), oks

        run = jax.jit(counter.wrap(jax.value_and_grad(_batched, argnums=(0, 3), has_aux=True)))

        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"):
            theta = jnp.float64(3.0)
            xs_mixed = jnp.array([[1.0, 2.0], [-1.0, 2.0], [2.0, 0.5]], dtype=jnp.float64)
            xs_all_ok = jnp.array([[1.0, 2.0], [1.5, 2.0], [2.0, 0.5]], dtype=jnp.float64)
            offsets = jnp.array([[1, 2], [3, 4], [5, 6]], dtype=jnp.int32)
            fallbacks = jnp.array([[10.0, 20.0], [5.0, 7.0], [1.0, 2.0]], dtype=jnp.float64)

            with counter.expect(new_traces=1):
                (val, oks), (g_theta, g_fb) = run(theta, xs_mixed, offsets, fallbacks)
                with jax.debug_nans(True):
                    (_, oks_all), (g_theta_all, _) = run(theta, xs_all_ok, offsets, fallbacks)

            np.testing.assert_array_equal(np.asarray(oks), [True, False, True])
            np.testing.assert_array_equal(np.asarray(oks_all), [True, True, True])
            # Converged lanes contribute 4 * (2 * x * theta + off) => d/dtheta = 8 * sum(x)
            # Lane 0: 8 * (1 + 2) = 24; lane 2: 8 * (2 + 0.5) = 20 => 44.0 (exact in IEEE-754).
            assert float(g_theta) == 44.0
            # Lane 1 falls back to (fb, 0.5 * fb) => sum = 1.5 * sum(fb) => grad wrt fb = 1.5.
            np.testing.assert_array_equal(
                np.asarray(g_fb),
                np.array([[0.0, 0.0], [1.5, 1.5], [0.0, 0.0]], dtype=np.float64),
            )
            # All-ok: 8 * ((1+2) + (1.5+2) + (2+0.5)) = 8 * 9 = 72.0.
            assert float(g_theta_all) == 72.0
            assert jnp.isfinite(val)

    def test_first_and_second_order_derivatives_on_converged_and_fallback_branches(self) -> None:
        def fake_solve(x: jax.Array) -> tuple[jax.Array, jax.Array]:
            ok = x[0] > jnp.zeros((), dtype=x.dtype)
            return guard_unconverged_tangents(x * x, ok), ok

        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"):
            x_ok = jnp.array([2.0, -3.0], dtype=jnp.float64)
            x_bad = jnp.array([-2.0, 3.0], dtype=jnp.float64)

            def f(x: jax.Array) -> jax.Array:
                out, _ = select_converged_or_fallback(fake_solve, x, 3.0 * x)
                return out

            np.testing.assert_array_equal(np.asarray(jax.jacfwd(f)(x_ok)), np.diag([4.0, -6.0]))
            np.testing.assert_array_equal(np.asarray(jax.jacrev(f)(x_ok)), np.diag([4.0, -6.0]))
            np.testing.assert_array_equal(np.asarray(jax.jacfwd(f)(x_bad)), np.diag([3.0, 3.0]))
            np.testing.assert_array_equal(np.asarray(jax.jacrev(f)(x_bad)), np.diag([3.0, 3.0]))

            def loss(x: jax.Array) -> jax.Array:
                return jnp.sum(f(x) ** 2)

            # Converged: f(x) = x^2 => sum(x^4), Hessian = diag(12 * x^2) = diag([48, 108]).
            np.testing.assert_array_equal(
                np.asarray(jax.hessian(loss)(x_ok)), np.diag([48.0, 108.0])
            )
            # Fallback: f(x) = 3x => sum(9 x^2), Hessian = diag([18, 18]).
            np.testing.assert_array_equal(
                np.asarray(jax.hessian(loss)(x_bad)), np.diag([18.0, 18.0])
            )

    def test_refuses_invalid_flag_or_mismatched_fallback_structure(self) -> None:
        with pytest.raises(TypeError, match="boolean"):
            select_converged_or_fallback(
                lambda x: (x, jnp.int32(1)),
                jnp.ones(2),
                jnp.zeros(2),
            )
        with pytest.raises(ValueError, match="scalar"):
            select_converged_or_fallback(
                lambda x: (x, jnp.array([True, False])),
                jnp.ones(2),
                jnp.zeros(2),
            )
        with pytest.raises(ValueError, match="structure"):
            select_converged_or_fallback(
                lambda x: ((x, x), jnp.asarray(True)),
                jnp.ones(2),
                jnp.zeros(2),
            )

    def test_broadcastable_non_inexact_and_mixed_dtype_fallbacks_differentiate_cleanly(
        self,
    ) -> None:
        # Non-inexact broadcastable leaf: int32[2] solution paired with scalar int32(0) fallback.
        def solve_with_int(x: jax.Array) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
            ok = x[0] > jnp.zeros((), dtype=x.dtype)
            return (2.0 * x, jnp.array([1, 2], dtype=jnp.int32)), ok

        with jax.numpy_dtype_promotion("strict"):
            x_ok = jnp.array([1.0, 2.0], dtype=jnp.float32)
            (sel, idx), (sel_t, _) = jax.jvp(
                lambda v: select_converged_or_fallback(
                    solve_with_int,
                    v,
                    (jnp.zeros((), dtype=jnp.float32), jnp.int32(0)),
                )[0],
                (x_ok,),
                (jnp.ones_like(x_ok),),
            )
            np.testing.assert_array_equal(np.asarray(sel), np.array([2.0, 4.0], dtype=jnp.float32))
            np.testing.assert_array_equal(
                np.asarray(sel_t), np.array([2.0, 2.0], dtype=jnp.float32)
            )
            np.testing.assert_array_equal(np.asarray(idx), np.array([1, 2], dtype=jnp.int32))

        # Mixed inexact/non-inexact under default promotion: float32 solution, int32 fallback.
        def solve_float(x: jax.Array) -> tuple[jax.Array, jax.Array]:
            ok = x[0] > 0.0
            return 2.0 * x, ok

        grad_ok = jax.grad(
            lambda v: jnp.sum(select_converged_or_fallback(solve_float, v, jnp.int32(0))[0])
        )(jnp.array([1.0, 2.0], dtype=jnp.float32))
        grad_fb = jax.grad(
            lambda v: jnp.sum(select_converged_or_fallback(solve_float, v, jnp.int32(0))[0])
        )(jnp.array([-1.0, 2.0], dtype=jnp.float32))
        np.testing.assert_array_equal(np.asarray(grad_ok), np.array([2.0, 2.0], dtype=jnp.float32))
        np.testing.assert_array_equal(np.asarray(grad_fb), np.array([0.0, 0.0], dtype=jnp.float32))


def test_combine_statuses_mixed_int_widths_under_strict_promotion() -> None:
    with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"):
        s32 = jnp.asarray(Status.SUCCESS, dtype=jnp.int32)
        s64 = jnp.asarray(Status.MAX_ITERS, dtype=jnp.int64)
        combined = jax.jit(combine_statuses)(s32, s64)
        assert combined.dtype == jnp.int64
        assert int(combined) == int(Status.MAX_ITERS)
