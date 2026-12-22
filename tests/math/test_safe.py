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
    pow2_divisor,
    safe_arccos,
    safe_arcsin,
    safe_asinh,
    safe_atan2,
    safe_divide,
    safe_hypot,
    safe_log,
    safe_norm,
    safe_root,
    safe_sqrt,
    scaled_norm,
)
from substrax.testing import by_package, counted_calls
from substrax.testing.accuracy import assert_forward_error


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
    np.testing.assert_array_equal(
        np.asarray(mixed)[[0, 1, 4]], np.array([0.0, 2.0, 3.0], dtype=np.float32)
    )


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
    assert float(jax.grad(jax.grad(safe_sqrt))(jnp.asarray(4.0))) == -0.03125


def test_safe_root_traced_order_under_jit() -> None:
    traced = jax.jit(lambda x, order: safe_root(x, order=order))
    np.testing.assert_array_equal(
        np.asarray(traced(jnp.asarray(4.0), jnp.asarray(2.0))),
        np.asarray(2.0, dtype=np.float32),
    )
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
        np.testing.assert_array_equal(np.asarray(jax.grad(fn)(zero)), np.zeros(3, dtype=np.float32))
        assert not bool(jnp.any(jnp.isnan(jax.hessian(fn)(zero))))
        assert not bool(jnp.any(jnp.isnan(jax.hessian(fn)(unit))))
        assert float(fn(unit)) == 5.0
        np.testing.assert_allclose(np.asarray(jax.grad(fn)(unit)), [0.6, 0.8, 0.0], rtol=1e-6)
        assert bool(jnp.isnan(fn(nan_v)))
        assert bool(jnp.any(jnp.isnan(jax.grad(fn)(nan_v))))

    # Axis and keepdims handling on 2D inputs, including integer promotion.
    mat = jnp.array([[3, 4], [0, 0]], dtype=jnp.int32)
    np.testing.assert_array_equal(
        np.asarray(safe_norm(mat, axis=-1)), np.array([5.0, 0.0], dtype=np.float32)
    )
    np.testing.assert_array_equal(
        np.asarray(scaled_norm(mat, axis=-1)), np.array([5.0, 0.0], dtype=np.float32)
    )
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

    # safe_asinh: the derivative is 1 / hypot(1, x) at 1e20, where x * x overflows float32.
    big = jnp.asarray(1e20, dtype=jnp.float32)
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


def test_pow2_divisor_exact_radix2_truncation_stop_gradient_and_dtypes() -> None:
    values = jnp.array(
        [0.0, -0.0, 1.0, 1.9999999, 2.0, -3.75, 0.25, 0.375, jnp.nan, jnp.inf, -jnp.inf],
        dtype=jnp.float32,
    )
    div = pow2_divisor(values)
    np.testing.assert_array_equal(
        np.asarray(div),
        np.array([1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 0.25, 0.25, 1.0, 1.0, 1.0], dtype=np.float32),
    )

    # Subnormals floor at finfo.tiny (matching between eager and jit under XLA CPU DAZ/FTZ), and
    # the top binade [2**127, finfo.max] caps at 1 / finfo.tiny == 2**126 so 1 / pow2_divisor(x)
    # stays normal whether callers evaluate x / d or x * (1 / d).
    tiny_f32 = float(jnp.finfo(jnp.float32).tiny)
    subnormal = jnp.asarray(tiny_f32 * 0.125, dtype=jnp.float32)
    assert float(pow2_divisor(subnormal)) == tiny_f32
    np.testing.assert_array_equal(
        np.asarray(pow2_divisor(subnormal)),
        np.asarray(jax.jit(pow2_divisor)(subnormal)),
    )
    max_f32 = jnp.asarray(jnp.finfo(jnp.float32).max, dtype=jnp.float32)
    assert float(pow2_divisor(max_f32)) == float(2.0**126)
    assert float(jnp.float32(1.0) / pow2_divisor(max_f32)) == tiny_f32
    np.testing.assert_array_equal(
        np.asarray(max_f32 * (jnp.float32(1.0) / pow2_divisor(max_f32))),
        np.asarray(max_f32 / pow2_divisor(max_f32)),
    )
    np.testing.assert_array_equal(
        np.asarray(jax.jit(lambda v: v * (jnp.float32(1.0) / pow2_divisor(v)))(max_f32)),
        np.asarray(max_f32 / pow2_divisor(max_f32)),
    )

    # Dividing and multiplying back by an exact normal power of two preserves normal float32 bits,
    # both element-wise and under broadcast division (where XLA lowers x / d[:, None] via 1 / d).
    grid = _magnitude_grid()
    div_grid = pow2_divisor(grid)
    np.testing.assert_array_equal(_bits((grid / div_grid) * div_grid), _bits(grid))
    bcast_rt = (grid[:, None] / div_grid[:, None]) * div_grid[:, None]
    np.testing.assert_array_equal(_bits(bcast_rt[:, 0]), _bits(grid))

    # Broadcast axis=1 scaled_norm in the top float32 octave [2**127, finfo.max] stays accurate
    # instead of flushing 1 / 2**127 to 0 under XLA CPU FTZ.
    top_octave_rows = jnp.array(
        [[2.0e38, 1.0e38, 1.0e38], [1.0, 2.0, 2.0]],
        dtype=jnp.float32,
    )
    row_norms = jax.jit(lambda m: scaled_norm(m, axis=1))(top_octave_rows)
    assert float(row_norms[0]) == pytest.approx(float(np.sqrt(6.0) * 1.0e38), rel=1e-6)
    assert float(row_norms[1]) == 3.0

    # stop_gradient produces exact zero derivative without tracing through bitcast_convert_type.
    grad_div = jax.grad(lambda x: jnp.sum(pow2_divisor(x)))(jnp.array([1.5, -6.0, 0.0]))
    np.testing.assert_array_equal(np.asarray(grad_div), np.zeros(3, dtype=np.float32))

    # Half-precision (including bfloat16 top-binade reciprocal and subnormal jit parity),
    # integer promotion, complex/bool refusal, and float64 under jax.enable_x64(True).
    for half_dt in (jnp.float16, jnp.bfloat16):
        h_div = pow2_divisor(jnp.array([3.5, 0.0], dtype=half_dt))
        assert h_div.dtype == half_dt
        np.testing.assert_array_equal(np.asarray(h_div), np.array([2.0, 1.0], dtype=half_dt))
        h_tiny = jnp.finfo(half_dt).tiny
        h_sub = jnp.asarray(h_tiny * half_dt(0.25), dtype=half_dt)
        np.testing.assert_array_equal(
            np.asarray(pow2_divisor(h_sub)),
            np.asarray(jax.jit(pow2_divisor)(h_sub)),
        )
        h_max = jnp.asarray(jnp.finfo(half_dt).max, dtype=half_dt)
        np.testing.assert_array_equal(
            np.asarray(jax.jit(lambda v, dt=half_dt: v * (dt(1.0) / pow2_divisor(v)))(h_max)),
            np.asarray(h_max / pow2_divisor(h_max)),
        )
    int_div = pow2_divisor(jnp.array([0, 7, 16], dtype=jnp.uint8))
    assert jnp.issubdtype(int_div.dtype, jnp.floating)
    np.testing.assert_array_equal(np.asarray(int_div), np.array([1.0, 4.0, 16.0]))

    for invalid in (True, jnp.array([True, False]), 1.0 + 2.0j, jnp.array([1.0 + 2.0j])):
        with pytest.raises(TypeError, match="real floating or integer"):
            pow2_divisor(invalid)  # type: ignore[arg-type]

    with jax.enable_x64(True):
        f64_vals = jnp.array([1.5e300, 3.0e-300, 0.0], dtype=jnp.float64)
        f64_div = jax.jit(jax.vmap(pow2_divisor))(f64_vals)
        assert f64_div.dtype == jnp.float64
        # Exact IEEE-754 radix-2 round-trip on normal float64 magnitudes across +/-300 decades.
        np.testing.assert_array_equal(
            np.asarray((f64_vals[:2] / f64_div[:2]) * f64_div[:2]),
            np.asarray(f64_vals[:2]),
        )
        assert float(f64_div[2]) == 1.0
        f64_sub = jnp.asarray(float(jnp.finfo(jnp.float64).tiny) * 0.25, dtype=jnp.float64)
        np.testing.assert_array_equal(
            np.asarray(pow2_divisor(f64_sub)),
            np.asarray(jax.jit(pow2_divisor)(f64_sub)),
        )


def test_safe_log_exact_primals_zero_derivatives_nan_preservation_and_transforms() -> None:
    grid = _magnitude_grid()
    ref_log = np.log(np.asarray(grid, dtype=np.float64))
    # For elementwise log(x), |J(x)| |x| = 1_N, so mixed 1-norm kappa = max(1, N / ||log(x)||_1).
    kappa_grid = max(1.0, float(ref_log.size / np.sum(np.abs(ref_log))))
    assert_forward_error(safe_log(grid), ref_log, condition=kappa_grid, what="safe_log eager")
    assert_forward_error(
        jax.jit(safe_log)(grid), ref_log, condition=kappa_grid, what="safe_log jit"
    )

    # At +/-0.0: returns fill_value with exact zero first and second derivatives.
    for z in (jnp.asarray(0.0), jnp.asarray(-0.0)):
        assert float(safe_log(z)) == 0.0
        assert float(safe_log(z, fill_value=-2.0)) == -2.0
        assert float(jax.grad(safe_log)(z)) == 0.0
        assert float(jax.grad(jax.grad(safe_log))(z)) == 0.0

    # Away from zero: exact derivatives 1/x and -1/x^2 (at x=2.0: 0.5 and -0.25 are exact binary).
    two = jnp.asarray(2.0, dtype=jnp.float32)
    assert float(jax.grad(safe_log)(two)) == 0.5
    assert float(jax.grad(jax.grad(safe_log))(two)) == -0.25

    # Complex inputs preserve exact holomorphic derivative 1/z away from 0 and 0 at 0.
    with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
        for c_dt in (jnp.complex64, jnp.complex128):
            z_vals = jnp.asarray([-1.0 + 1.0j, -1.0j, 0.0 + 0.0j], dtype=c_dt)
            z_tan = jnp.ones_like(z_vals)
            c_val, c_jvp = jax.jvp(safe_log, (z_vals,), (z_tan,))
            assert c_val.dtype == c_dt
            assert c_jvp.dtype == c_dt
            # 1 / (-1 + 1j) = -0.5 - 0.5j, 1 / (-1j) = +1j, and 0 at 0 are exact binary floats.
            np.testing.assert_array_equal(
                np.asarray(c_jvp),
                np.array([-0.5 - 0.5j, 1.0j, 0.0 + 0.0j], dtype=c_dt),
            )
    z_nan = jnp.asarray(jnp.nan + 0.0j, dtype=jnp.complex64)
    _, z_nan_t = jax.jvp(safe_log, (z_nan,), (jnp.asarray(1.0 + 0.0j, dtype=jnp.complex64),))
    assert bool(jnp.isnan(z_nan_t))

    # Entropy term x * safe_log(x) is exact 0 with finite derivative 0 at x = 0.
    def entropy_term(x: jax.Array) -> jax.Array:
        return x * safe_log(x)

    assert float(entropy_term(jnp.asarray(0.0))) == 0.0
    assert float(jax.grad(entropy_term)(jnp.asarray(0.0))) == 0.0

    # Domain errors (x < 0) and NaN propagate NaN in primal and gradient.
    assert bool(jnp.isnan(safe_log(jnp.asarray(jnp.nan))))
    assert bool(jnp.all(jnp.isnan(safe_log(jnp.array([-1.0, -1e-7, -jnp.inf])))))
    assert bool(jnp.isnan(jax.grad(safe_log)(jnp.asarray(-1.0))))
    assert float(safe_log(jnp.asarray(jnp.inf))) == float(jnp.inf)

    # Strict dtype promotion, debug_nans on valid non-negative inputs, float64, half dtypes,
    # integer promotion, vmap, and NNX tree mode (graph=False).
    with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
        for dt in (jnp.float16, jnp.bfloat16, jnp.float32, jnp.float64):
            arr = jnp.asarray([0.0, 1.0, 4.0], dtype=dt)
            out = jax.jit(jax.vmap(safe_log))(arr)
            assert out.dtype == dt
            assert float(out[0]) == 0.0
            assert float(out[1]) == 0.0
            grad_out = jax.jit(jax.grad(lambda v: jnp.sum(safe_log(v))))(arr)
            assert grad_out.dtype == dt
            assert float(grad_out[0]) == 0.0
            assert float(grad_out[1]) == 1.0
            assert float(grad_out[2]) == 0.25

    int_out = safe_log(jnp.array([0, 1], dtype=jnp.int32))
    assert jnp.issubdtype(int_out.dtype, jnp.floating)
    np.testing.assert_array_equal(np.asarray(int_out), np.array([0.0, 0.0], dtype=np.float32))

    class _LogModule(nnx.Module):
        def __init__(self) -> None:
            self.scale = nnx.Param(jnp.array([1.0, 2.0], dtype=jnp.float32))

        def __call__(self, x: jax.Array) -> jax.Array:
            return safe_log(self.scale[...] * x)

    mod = _LogModule()
    out_tree = nnx.jit(lambda m, v: m(v), graph=False)(
        mod, jnp.array([0.0, 1.0], dtype=jnp.float32)
    )
    assert float(out_tree[0]) == 0.0
    assert_forward_error(
        out_tree[1],
        np.log(np.float64(2.0)),
        condition=float(1.0 / np.log(2.0)),
        what="safe_log nnx tree mode",
    )


def test_safe_sqrt_root_and_complex_norms_under_strict_and_debug_flags() -> None:
    with (
        jax.enable_x64(True),
        jax.numpy_dtype_promotion("strict"),
        jax.debug_nans(True),
        jax.debug_infs(True),
    ):
        # Integer promotion under strict dtype promotion.
        int_arr = jnp.array([0, 4, 9], dtype=jnp.int32)
        np.testing.assert_array_equal(
            np.asarray(jax.jit(safe_sqrt)(int_arr)),
            np.array([0.0, 2.0, 3.0], dtype=jnp.float32),
        )
        np.testing.assert_array_equal(
            np.asarray(jax.jit(lambda v: safe_root(v, order=2))(int_arr)),
            np.array([0.0, 2.0, 3.0], dtype=jnp.float32),
        )
        cube_out = jax.jit(lambda v: safe_root(v, order=3.0))(
            jnp.array([0, 8, 27], dtype=jnp.int32)
        )
        assert_forward_error(
            cube_out,
            np.array([0.0, 2.0, 3.0], dtype=np.float64),
            condition=1.0,
            what="safe_root int32 order=3 strict",
        )

        # Complex64 and complex128 Euclidean norms: real output, exact magnitudes, zero grad at 0,
        # and overflow/underflow invariance across extreme complex magnitudes.
        for c_dt, r_dt in ((jnp.complex64, jnp.float32), (jnp.complex128, jnp.float64)):
            z = jnp.array([3.0 + 4.0j, 0.0 + 0.0j], dtype=c_dt)
            z_zero = jnp.zeros(2, dtype=c_dt)
            for norm_fn in (safe_norm, scaled_norm):
                out = jax.jit(norm_fn)(z)
                assert out.dtype == r_dt
                assert_forward_error(out, np.float64(5.0), condition=1.0, what=f"{norm_fn} {c_dt}")
                assert float(jax.jit(norm_fn)(z_zero)) == 0.0
                g_zero = jax.jit(jax.grad(norm_fn))(z_zero)
                assert g_zero.dtype == c_dt
                np.testing.assert_array_equal(np.asarray(g_zero), np.zeros(2, dtype=c_dt))
                g_z = jax.jit(jax.grad(norm_fn))(z)
                assert g_z.dtype == c_dt
                # JAX grad of real f(z) = ||z||_2 returns conj(z) / ||z||_2 (bilinear convention).
                expected_g = np.array([0.6 - 0.8j, 0.0 + 0.0j], dtype=np.complex128)
                ref_jax_g = jax.grad(jnp.linalg.norm)(z)
                assert_forward_error(
                    jnp.stack([jnp.real(g_z), jnp.imag(g_z)]),
                    np.stack([expected_g.real, expected_g.imag]),
                    condition=1.0,
                    what=f"grad {norm_fn} {c_dt}",
                )
                assert_forward_error(
                    jnp.stack([jnp.real(g_z), jnp.imag(g_z)]),
                    np.stack([np.asarray(jnp.real(ref_jax_g)), np.asarray(jnp.imag(ref_jax_g))]),
                    condition=1.0,
                    what=f"grad parity vs jnp.linalg.norm {norm_fn} {c_dt}",
                )

            # Axis/keepdims and extreme complex magnitudes in scaled_norm.
            mat = jnp.array([[3.0 + 4.0j, 0.0j], [0.0j, 0.0j]], dtype=c_dt)
            row_n = jax.jit(lambda m: scaled_norm(m, axis=-1))(mat)
            assert row_n.dtype == r_dt
            assert row_n.shape == (2,)
            assert_forward_error(
                row_n, np.array([5.0, 0.0], dtype=np.float64), condition=1.0, what=f"row {c_dt}"
            )
            assert scaled_norm(mat, axis=-1, keepdims=True).shape == (2, 1)

            huge_c = jnp.array([1e30 + 1e30j, 0.0j], dtype=c_dt)
            tiny_c = jnp.array([1e-30 + 1e-30j, 0.0j], dtype=c_dt)
            assert_forward_error(
                jax.jit(scaled_norm)(huge_c),
                np.float64(np.sqrt(2.0) * 1e30),
                condition=1.0,
                what=f"huge scaled_norm {c_dt}",
            )
            assert_forward_error(
                jax.jit(scaled_norm)(tiny_c),
                np.float64(np.sqrt(2.0) * 1e-30),
                condition=1.0,
                what=f"tiny scaled_norm {c_dt}",
            )

    # Complex NaN propagates NaN (outside debug_nans).
    z_nan = jnp.array([jnp.nan + 0.0j, 1.0 + 0.0j], dtype=jnp.complex64)
    assert bool(jnp.isnan(scaled_norm(z_nan)))
    assert bool(jnp.isnan(safe_norm(z_nan)))

    # Single-sqrt compiled HLO invariant holds on complex64 forward and backward passes.
    sample_c = jnp.ones((64, 3), dtype=jnp.complex64)
    for norm_fn in (
        lambda a: safe_norm(a, axis=-1),
        lambda a: scaled_norm(a, axis=-1),
    ):
        fwd_hlo = jax.jit(norm_fn).lower(sample_c).compile().as_text()
        bwd_hlo = (
            jax.jit(jax.grad(lambda a, f=norm_fn: jnp.sum(f(a))))
            .lower(sample_c)
            .compile()
            .as_text()
        )
        assert fwd_hlo is not None
        assert bwd_hlo is not None
        assert fwd_hlo.count("sqrt(") == 1
        assert bwd_hlo.count("sqrt(") == 1


def test_safe_root_square_root_matches_jnp_sqrt_dispatch_budget() -> None:
    """Order-2 ``safe_root`` dispatches through ``safe_sqrt`` without extra eager Python calls."""
    scalar = jnp.asarray(4.0, dtype=jnp.float32)
    jax_keys = by_package("jax")

    jnp.sqrt(scalar)
    safe_root(scalar)

    with counted_calls(jax_keys) as sqrt_counted:
        jnp.sqrt(scalar)
    with counted_calls(jax_keys) as safe_counted:
        safe_root(scalar)

    assert sum(safe_counted.values()) <= sum(sqrt_counted.values()) + 2
