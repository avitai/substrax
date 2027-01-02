"""Tests for ``substrax.testing.jaxpr`` live min/max equality-gradient checks."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from substrax.math import (
    matrix_inv_sqrtm,
    matrix_log_spd,
    matrix_sqrtm,
    pow2_divisor,
    safe_max,
    safe_min,
    scaled_norm,
    scaled_norm_pair,
    scaled_norm_ratio,
)
from substrax.testing import run_python
from substrax.testing.jaxpr import (
    assert_no_minmax_equality_gradients,
    find_minmax_equality_gradients,
    MinMaxEqualityGradient,
)


def test_importing_substrax_testing_does_not_import_jax() -> None:
    """Keeping ``substrax.testing.jaxpr`` separate preserves JAX-free package import."""
    code = (
        "import sys; import substrax.testing; "
        "from substrax.testing import report; "
        "report('jax' in sys.modules)"
    )
    assert run_python(code, timeout=120.0).check().report_as(bool) is False


class TestFindMinMaxEqualityGradients:
    """Positive and negative controls for ``find_minmax_equality_gradients``."""

    @pytest.mark.parametrize(
        ("prim_name", "fn"),
        [("reduce_min", jnp.min), ("reduce_max", jnp.max)],
        ids=["min", "max"],
    )
    def test_detects_jnp_min_and_max_across_transforms(
        self,
        prim_name: str,
        fn: object,
    ) -> None:
        x = jnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=jnp.float32)

        def loss(z: jax.Array) -> jax.Array:
            return jnp.sum(fn(z * z + 1.0, axis=-1))  # type: ignore[operator]

        def scan_loss(z: jax.Array) -> jax.Array:
            def body(carry: jax.Array, row: jax.Array) -> tuple[jax.Array, None]:
                return carry + fn(row * row + 1.0), None  # type: ignore[operator]

            total, _ = jax.lax.scan(body, jnp.zeros((), dtype=z.dtype), z)
            return total

        def cond_loss(z: jax.Array) -> jax.Array:
            return jax.lax.cond(
                True,
                lambda a: jnp.sum(fn(a * a + 1.0, axis=-1)),  # type: ignore[operator]
                jnp.sum,
                z,
            )

        def while_loss(z: jax.Array) -> jax.Array:
            def cond_fn(state: tuple[jax.Array, jax.Array]) -> jax.Array:
                step, _ = state
                return step < 2

            def body_fn(state: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
                step, acc = state
                return step + 1, acc + jnp.sum(fn(z * z + acc, axis=-1))  # type: ignore[operator]

            _, total = jax.lax.while_loop(cond_fn, body_fn, (jnp.int32(0), jnp.zeros((), z.dtype)))
            return total

        cases = {
            "grad": jax.make_jaxpr(jax.grad(loss))(x),
            "grad(jit)": jax.make_jaxpr(jax.grad(jax.jit(loss)))(x),
            "jacfwd": jax.make_jaxpr(jax.jacfwd(loss))(x),
            "jacfwd(jit)": jax.make_jaxpr(jax.jacfwd(jax.jit(loss)))(x),
            "grad(checkpoint)": jax.make_jaxpr(jax.grad(jax.checkpoint(loss)))(x),
            "grad(scan)": jax.make_jaxpr(jax.grad(scan_loss))(x),
            "grad(cond)": jax.make_jaxpr(jax.grad(cond_loss))(x),
            "grad(vmap)": jax.make_jaxpr(
                jax.grad(lambda z: jnp.sum(jax.vmap(lambda r: fn(r * r + 1.0))(z)))  # type: ignore[operator]
            )(x),
            "jacfwd(while)": jax.make_jaxpr(jax.jacfwd(while_loss))(x),
        }

        for label, closed_jaxpr in cases.items():
            found = find_minmax_equality_gradients(closed_jaxpr)
            assert found, f"expected finding for {prim_name} under {label}"
            assert all(isinstance(item, MinMaxEqualityGradient) for item in found)
            assert all(item.primitive == prim_name for item in found)
            assert all("\x1b[" not in item.equation for item in found)
            # Also accepts unwrapped Jaxpr directly.
            assert find_minmax_equality_gradients(closed_jaxpr.jaxpr) == found

    def test_accepts_safe_min_and_safe_max_across_transforms(self) -> None:
        x = jnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=jnp.float32)

        for fn in (safe_min, safe_max):

            def loss(z: jax.Array, _fn: object = fn) -> jax.Array:
                return jnp.sum(_fn(z * z + 1.0, axis=-1))  # type: ignore[operator]

            def scan_loss(z: jax.Array, _fn: object = fn) -> jax.Array:
                def body(carry: jax.Array, row: jax.Array) -> tuple[jax.Array, None]:
                    return carry + _fn(row * row + 1.0), None  # type: ignore[operator]

                total, _ = jax.lax.scan(body, jnp.zeros((), dtype=z.dtype), z)
                return total

            def cond_loss(z: jax.Array, _fn: object = fn) -> jax.Array:
                return jax.lax.cond(
                    True,
                    lambda a: jnp.sum(_fn(a * a + 1.0, axis=-1)),  # type: ignore[operator]
                    jnp.sum,
                    z,
                )

            for traced in (
                jax.make_jaxpr(jax.grad(loss))(x),
                jax.make_jaxpr(jax.grad(jax.jit(loss)))(x),
                jax.make_jaxpr(jax.jacfwd(jax.jit(loss)))(x),
                jax.make_jaxpr(jax.grad(jax.checkpoint(loss)))(x),
                jax.make_jaxpr(jax.grad(scan_loss))(x),
                jax.make_jaxpr(jax.grad(cond_loss))(x),
            ):
                assert find_minmax_equality_gradients(traced) == []

    def test_ignores_dead_and_stopped_gradient_maxima(self) -> None:
        x = jnp.array([[1.0, -3.0, 2.0], [0.5, 4.0, -1.5]], dtype=jnp.float32)

        # stop_gradient BEFORE max (scaled_norm / scaled_norm_pair / scaled_norm_ratio)
        assert (
            find_minmax_equality_gradients(
                jax.make_jaxpr(jax.grad(lambda z: jnp.sum(scaled_norm(z * z + 1.0, axis=-1))))(x)
            )
            == []
        )
        assert (
            find_minmax_equality_gradients(
                jax.make_jaxpr(
                    jax.grad(lambda z: jnp.sum(scaled_norm_pair(z * z + 1.0, axis=-1)[1]))
                )(x)
            )
            == []
        )
        assert (
            find_minmax_equality_gradients(
                jax.make_jaxpr(
                    jax.grad(lambda z: jnp.sum(scaled_norm_ratio(z * z + 1.0, z + 2.0, axis=-1)))
                )(x)
            )
            == []
        )

        # stop_gradient AFTER max (pow2_divisor): grad emits dead eq equations that must be ignored.
        def pow2_after_max(z: jax.Array) -> jax.Array:
            s = jnp.max(jnp.abs(z * z + 1.0), axis=-1, keepdims=True)
            return jnp.sum((z / pow2_divisor(s)) ** 2)

        assert find_minmax_equality_gradients(jax.make_jaxpr(jax.grad(pow2_after_max))(x)) == []
        assert (
            find_minmax_equality_gradients(jax.make_jaxpr(jax.grad(jax.jit(pow2_after_max)))(x))
            == []
        )

        # Comparing max against a constant scalar (not the reduced operand) is not the rule bug.
        def max_eq_zero(z: jax.Array) -> jax.Array:
            s = jax.lax.stop_gradient(jnp.max(jnp.abs(z), axis=-1))
            return jnp.sum(jnp.where(s == 0.0, 0.0, jnp.sum(z * z, axis=-1)))

        assert find_minmax_equality_gradients(jax.make_jaxpr(jax.grad(max_eq_zero))(x)) == []

    def test_spd_grad_and_hvp_have_no_live_minmax_equality_gradients(self) -> None:
        """All SPD operators (including nested expm JVP in matrix_log_spd HVP) stay clean."""
        a = jnp.array([[3.0, 0.5], [0.5, 2.0]], dtype=jnp.float32)
        v = jnp.array([[0.1, 0.2], [0.2, -0.1]], dtype=jnp.float32)
        for fn in (matrix_sqrtm, matrix_inv_sqrtm, matrix_log_spd):

            def loss(m: jax.Array, _fn: object = fn) -> jax.Array:
                return jnp.sum(_fn(m))  # type: ignore[operator]

            assert find_minmax_equality_gradients(jax.make_jaxpr(jax.grad(loss))(a)) == []
            assert find_minmax_equality_gradients(jax.make_jaxpr(jax.grad(jax.jit(loss)))(a)) == []
            hvp_jaxpr = jax.make_jaxpr(
                lambda m, t, _loss=loss: jax.jvp(jax.grad(_loss), (m,), (t,))[1]
            )(a, v)
            assert find_minmax_equality_gradients(hvp_jaxpr) == []

    def test_cross_jit_boundary_detection(self) -> None:
        """Detect live eq even when reduce_min and eq are split across a jit boundary."""
        x = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)
        inner_min = jax.jit(jnp.min)

        def split_loss(z: jax.Array) -> jax.Array:
            y = z * z + 1.0
            m = inner_min(y)
            return jnp.sum(jnp.where(y == m, y, 0.0))

        assert find_minmax_equality_gradients(jax.make_jaxpr(split_loss)(x))


class TestAssertNoMinMaxEqualityGradients:
    """Behavior of the ``assert_no_minmax_equality_gradients`` assertion helper."""

    def test_passes_for_clean_functions_and_fails_with_context_for_jnp_min(self) -> None:
        x = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)
        y = jnp.array([4.0, 5.0, 6.0], dtype=jnp.float32)

        assert_no_minmax_equality_gradients(
            lambda a, b: safe_min(a * a + b * b), x, y, argnums=(0, 1), what="clean_pair"
        )

        with pytest.raises(AssertionError, match="bad_pair") as exc_info:
            assert_no_minmax_equality_gradients(
                lambda a, b: jnp.min(a * a + b * b), x, y, argnums=(0, 1), what="bad_pair"
            )
        assert "reduce_min" in str(exc_info.value)

        with pytest.raises(AssertionError, match="reduce_max"):
            assert_no_minmax_equality_gradients(lambda a: jnp.max(a * a), x, check_jit=False)
