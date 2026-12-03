"""Tests for ``substrax.math`` autograd-safe elementary primitives."""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from substrax.math import (
    floor_at,
    safe_arccos,
    safe_arcsin,
    safe_asinh,
    safe_atan2,
    safe_divide,
    safe_hypot,
    safe_norm,
    safe_root,
    safe_sqrt,
    scaled_norm,
)


def _magnitude_grid() -> jax.Array:
    """20,000 positive float32 values spanning twelve orders of magnitude."""
    rng = np.random.default_rng(0)
    spread = np.concatenate([rng.random(8_000), rng.random(6_000) * 1e6, rng.random(6_000) * 1e-6])
    return jnp.asarray(spread, dtype=jnp.float32)


def _bits(values: jax.Array) -> np.ndarray:
    """Float32 bit patterns so a 1-ULP difference cannot hide behind a tolerance."""
    return np.asarray(values, dtype=np.float32).view(np.uint32)


@pytest.mark.parametrize("order", [1.0, 2.0, 3.0])
def test_safe_root_values_match_plain_root(order: float) -> None:
    values = jnp.array([0.0, 0.25, 4.0, 27.0])
    np.testing.assert_allclose(
        np.asarray(safe_root(values, order=order)),
        np.asarray(values) ** (1.0 / order),
        rtol=1e-6,
    )


@pytest.mark.parametrize("order", [2.0, 3.0])
def test_safe_root_derivative_at_zero_is_zero(order: float) -> None:
    plain = jax.grad(lambda x: x ** (1.0 / order))(0.0)
    assert not bool(jnp.isfinite(plain))

    assert float(jax.grad(lambda x: safe_root(x, order=order))(0.0)) == 0.0
    at_four = float(jax.grad(lambda x: safe_root(x, order=order))(4.0))
    assert at_four == pytest.approx((1.0 / order) * 4.0 ** (1.0 / order - 1.0))


def test_safe_root_and_sqrt_preserve_nan_and_domain_errors() -> None:
    assert bool(jnp.isnan(safe_sqrt(jnp.asarray(jnp.nan))))
    assert bool(jnp.isnan(safe_root(jnp.asarray(jnp.nan), order=3.0)))
    assert bool(jnp.all(jnp.isnan(safe_sqrt(jnp.array([-4.0, -1e-7, -jnp.inf])))))
    assert bool(jnp.isnan(jax.grad(safe_sqrt)(jnp.asarray(-4.0))))
    assert bool(jnp.isnan(safe_root(jnp.asarray(-27.0), order=3.0)))
    assert float(safe_sqrt(jnp.asarray(jnp.inf))) == float(jnp.inf)

    mixed = safe_root(jnp.array([0.0, 4.0, jnp.nan, -4.0, 9.0]))
    np.testing.assert_array_equal(np.asarray(jnp.isnan(mixed)), [False, False, True, True, False])
    np.testing.assert_allclose(np.asarray(mixed)[[0, 1, 4]], [0.0, 2.0, 3.0], rtol=1e-6)


def test_safe_sqrt_order_two_bit_exact_and_negative_zero_guarded() -> None:
    grid = _magnitude_grid()
    np.testing.assert_array_equal(_bits(safe_sqrt(grid)), _bits(jnp.sqrt(grid)))
    np.testing.assert_array_equal(
        _bits(safe_root(grid, order=2)), _bits(safe_root(grid, order=2.0))
    )
    np.testing.assert_array_equal(_bits(safe_root(grid)), _bits(jax.jit(safe_root)(grid)))
    np.testing.assert_array_equal(_bits(safe_root(grid, order=3.0)), _bits(grid ** (1.0 / 3.0)))

    assert _bits(safe_sqrt(jnp.asarray(-0.0)))[()] == 0x0000_0000
    assert float(jax.grad(safe_sqrt)(jnp.asarray(-0.0))) == 0.0
    assert float(jax.grad(jax.grad(safe_sqrt))(jnp.asarray(0.0))) == 0.0
    assert float(jax.grad(jax.grad(safe_sqrt))(jnp.asarray(4.0))) == pytest.approx(-0.03125)


def test_safe_root_traced_order_under_jit() -> None:
    traced = jax.jit(lambda x, order: safe_root(x, order=order))
    np.testing.assert_allclose(np.asarray(traced(jnp.asarray(4.0), jnp.asarray(2.0))), 2.0)
    np.testing.assert_allclose(
        np.asarray(traced(jnp.asarray(27.0), jnp.asarray(3.0))), 3.0, rtol=1e-6
    )
    assert float(jax.jit(jax.grad(lambda x: traced(x, jnp.asarray(2.0))))(jnp.asarray(0.0))) == 0.0


def test_safe_norm_and_scaled_norm_properties_and_hlo_counts() -> None:
    zero = jnp.zeros(3, dtype=jnp.float32)
    unit = jnp.array([3.0, 4.0, 0.0], dtype=jnp.float32)
    nan_v = jnp.array([jnp.nan, 1.0, 0.0], dtype=jnp.float32)

    for fn in (safe_norm, scaled_norm):
        assert float(fn(zero)) == 0.0
        np.testing.assert_allclose(np.asarray(jax.grad(fn)(zero)), [0.0, 0.0, 0.0])
        assert not bool(jnp.any(jnp.isnan(jax.hessian(fn)(zero))))
        assert not bool(jnp.any(jnp.isnan(jax.hessian(fn)(unit))))
        assert float(fn(unit)) == pytest.approx(5.0)
        np.testing.assert_allclose(np.asarray(jax.grad(fn)(unit)), [0.6, 0.8, 0.0], rtol=1e-6)
        assert bool(jnp.isnan(fn(nan_v)))
        assert bool(jnp.any(jnp.isnan(jax.grad(fn)(nan_v))))

    # Axis and keepdims handling on 2D inputs, including integer promotion.
    mat = jnp.array([[3, 4], [0, 0]], dtype=jnp.int32)
    np.testing.assert_allclose(np.asarray(safe_norm(mat, axis=-1)), [5.0, 0.0])
    np.testing.assert_allclose(np.asarray(scaled_norm(mat, axis=-1)), [5.0, 0.0])
    assert safe_norm(mat, axis=-1, keepdims=True).shape == (2, 1)
    assert scaled_norm(mat, axis=-1, keepdims=True).shape == (2, 1)

    # Overflow/underflow invariance of scaled_norm across float32 extremes.
    huge = jnp.array([1e30, 1e30, 0.0], dtype=jnp.float32)
    tiny = jnp.array([1e-30, 1e-30, 0.0], dtype=jnp.float32)
    huge_val, huge_grad = jax.value_and_grad(scaled_norm)(huge)
    tiny_val, tiny_grad = jax.value_and_grad(scaled_norm)(tiny)
    assert float(huge_val) == pytest.approx(np.sqrt(2.0) * 1e30, rel=1e-6)
    assert float(tiny_val) == pytest.approx(np.sqrt(2.0) * 1e-30, rel=1e-6)
    np.testing.assert_allclose(np.asarray(huge_grad), [np.sqrt(0.5), np.sqrt(0.5), 0.0], rtol=1e-6)
    np.testing.assert_allclose(np.asarray(tiny_grad), [np.sqrt(0.5), np.sqrt(0.5), 0.0], rtol=1e-6)

    # Single-sqrt compiled HLO invariant (forward and backward).
    sample = jnp.ones((64, 3), dtype=jnp.float32)
    for norm_fn in (
        lambda a: safe_norm(a, axis=-1),
        lambda a: scaled_norm(a, axis=-1),
    ):
        fwd_hlo = jax.jit(norm_fn).lower(sample).compile().as_text()
        bwd_hlo = (
            jax.jit(jax.grad(lambda a, f=norm_fn: jnp.sum(f(a)))).lower(sample).compile().as_text()
        )
        assert fwd_hlo is not None
        assert bwd_hlo is not None
        assert fwd_hlo.count("sqrt(") == 1
        assert bwd_hlo.count("sqrt(") == 1


def test_safe_hypot_floor_at_and_safe_asinh() -> None:
    # safe_hypot: zero, extreme scales, NaN propagation.
    assert float(safe_hypot(0.0, 0.0)) == 0.0
    g0 = jax.grad(safe_hypot, argnums=(0, 1))(0.0, 0.0)
    assert tuple(float(v) for v in g0) == (0.0, 0.0)
    huge_h = safe_hypot(jnp.asarray(1e30, dtype=jnp.float32), jnp.asarray(1.0, dtype=jnp.float32))
    assert float(huge_h) == pytest.approx(1e30, rel=1e-6)
    assert bool(jnp.isnan(safe_hypot(jnp.asarray(jnp.nan), jnp.asarray(1.0))))

    # floor_at: preserves NaN and clamps below floor.
    vals = jnp.array([-1.0, 0.5, 2.0, jnp.nan])
    floored = floor_at(vals, 0.0)
    np.testing.assert_array_equal(np.asarray(jnp.isnan(floored)), [False, False, False, True])
    np.testing.assert_allclose(np.asarray(floored)[:3], [0.0, 0.5, 2.0])
    assert float(jax.grad(lambda a: floor_at(a, 0.0))(jnp.asarray(-1.0))) == 0.0
    assert float(jax.grad(lambda a: floor_at(a, 0.0))(jnp.asarray(2.0))) == 1.0

    # safe_asinh: finite derivative at 1e20 where jnp.arcsinh's derivative underflows to 0.
    big = jnp.asarray(1e20, dtype=jnp.float32)
    assert float(jax.grad(jnp.arcsinh)(big)) == 0.0
    assert float(jax.grad(safe_asinh)(big)) == pytest.approx(1e-20, rel=1e-5)
    assert float(safe_asinh(jnp.asarray(2.0))) == pytest.approx(float(jnp.arcsinh(2.0)))


def test_safe_divide_exact_float64_and_nan_propagation() -> None:
    with jax.enable_x64(True):
        val = safe_divide(jnp.asarray(1.0), jnp.asarray(2.0))
        assert float(val) == 0.5
        val0, grads0 = jax.value_and_grad(safe_divide, argnums=(0, 1))(
            jnp.asarray(1.0), jnp.asarray(0.0)
        )
        assert float(val0) == 0.0
        assert tuple(float(g) for g in grads0) == (0.0, 0.0)
        assert float(safe_divide(jnp.asarray(1.0), jnp.asarray(0.0), fill_value=7.0)) == 7.0
        assert bool(jnp.isnan(safe_divide(jnp.asarray(jnp.nan), jnp.asarray(2.0))))
        assert bool(jnp.isnan(safe_divide(jnp.asarray(1.0), jnp.asarray(jnp.nan))))
        assert bool(jnp.isnan(safe_divide(jnp.asarray(jnp.nan), jnp.asarray(0.0))))
        h0 = jax.hessian(lambda v: safe_divide(v[0], v[1]))(jnp.array([1.0, 0.0]))
        assert not bool(jnp.any(jnp.isnan(h0)))


@pytest.mark.parametrize(
    ("fn", "plain_fn", "sign"),
    [
        (safe_arccos, jnp.arccos, -1.0),
        (safe_arcsin, jnp.arcsin, 1.0),
    ],
)
def test_safe_arccos_and_arcsin_endpoints_cancellation_and_second_order(
    fn: Callable[[jax.Array], jax.Array],
    plain_fn: Callable[[jax.Array], jax.Array],
    sign: float,
) -> None:
    with jax.enable_x64(True):
        # Positive control: built-in derivative is infinite at +/-1.
        assert not bool(jnp.isfinite(jax.grad(plain_fn)(jnp.asarray(1.0))))

        for endpoint in (1.0, -1.0):
            x = jnp.asarray(endpoint)
            val, grad = jax.value_and_grad(fn)(x)
            assert float(val) == pytest.approx(float(plain_fn(x)))
            assert float(grad) == 0.0
            assert float(jax.grad(jax.grad(fn))(x)) == 0.0

        # Near-endpoint accuracy without catastrophic cancellation in 1 - x^2.
        near = jnp.asarray(1.0 - 1e-10)
        expected_deriv = sign / np.sqrt((1.0 - float(near)) * (1.0 + float(near)))
        assert float(jax.grad(fn)(near)) == pytest.approx(expected_deriv, rel=1e-12)

        # Out-of-domain and NaN propagate NaN.
        assert bool(jnp.isnan(fn(jnp.asarray(jnp.nan))))
        assert bool(jnp.isnan(fn(jnp.asarray(1.5))))
        assert bool(jnp.isnan(jax.grad(fn)(jnp.asarray(1.5))))


def test_safe_atan2_origin_scales_and_second_order() -> None:
    with jax.enable_x64(True):
        # Positive control: built-in jnp.arctan2 produces NaN gradients at (0, 0).
        plain_grad = jax.grad(jnp.arctan2, argnums=(0, 1))(jnp.asarray(0.0), jnp.asarray(0.0))
        assert all(bool(jnp.isnan(g)) for g in plain_grad)

        val0, grad0 = jax.value_and_grad(safe_atan2, argnums=(0, 1))(
            jnp.asarray(0.0), jnp.asarray(0.0)
        )
        assert float(val0) == 0.0
        assert tuple(float(g) for g in grad0) == (0.0, 0.0)
        hess0 = jax.hessian(lambda v: safe_atan2(v[0], v[1]))(jnp.array([0.0, 0.0]))
        assert not bool(jnp.any(jnp.isnan(hess0)))

        # Exact interior primal and analytical gradient (x / r^2, -y / r^2).
        y, x = jnp.asarray(3.0), jnp.asarray(4.0)
        val, (gy, gx) = jax.value_and_grad(safe_atan2, argnums=(0, 1))(y, x)
        assert float(val) == pytest.approx(float(jnp.arctan2(y, x)), rel=1e-15)
        assert float(gy) == pytest.approx(4.0 / 25.0, rel=1e-15)
        assert float(gx) == pytest.approx(-3.0 / 25.0, rel=1e-15)

        # NaN propagation in either argument.
        assert bool(jnp.isnan(safe_atan2(jnp.asarray(jnp.nan), jnp.asarray(1.0))))
        assert bool(jnp.isnan(safe_atan2(jnp.asarray(0.0), jnp.asarray(jnp.nan))))

    # Overflow/underflow-free float32 gradients at extreme magnitudes.
    for scale in (1e20, 1e-30):
        ys = jnp.asarray(scale, dtype=jnp.float32)
        xs = jnp.asarray(scale, dtype=jnp.float32)
        gy_s, gx_s = jax.grad(safe_atan2, argnums=(0, 1))(ys, xs)
        assert float(gy_s) == pytest.approx(0.5 / scale, rel=1e-5)
        assert float(gx_s) == pytest.approx(-0.5 / scale, rel=1e-5)


def test_flax_nnx_tree_mode_and_vmap_compatibility() -> None:
    class _NormModule(nnx.Module):
        def __init__(self) -> None:
            self.scale = nnx.Param(jnp.ones(3, dtype=jnp.float32))

        def __call__(self, x: jax.Array) -> jax.Array:
            v = x * self.scale[...]
            n = safe_norm(v, axis=-1)
            sn = scaled_norm(v, axis=-1)
            ang = safe_atan2(v[..., 1], v[..., 0])
            cos_v = safe_divide(v[..., 0], n)
            return n + sn + ang + safe_arccos(jnp.clip(cos_v, -1.0, 1.0))

    module = _NormModule()
    batch = jnp.array([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0]], dtype=jnp.float32)

    @nnx.jit(graph=False)
    def forward_and_loss(mod: _NormModule, inp: jax.Array) -> jax.Array:
        return jnp.sum(mod(inp))

    loss, grads = nnx.value_and_grad(forward_and_loss)(module, batch)
    assert bool(jnp.isfinite(loss))
    assert bool(jnp.all(jnp.isfinite(grads["scale"][...])))

    mapped = jax.vmap(lambda row: safe_atan2(row[1], row[0]))(batch)
    assert mapped.shape == (2,)
    assert bool(jnp.all(jnp.isfinite(mapped)))
