"""Tests for ``substrax.math.masked_mean``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from substrax.math import masked_mean
from substrax.testing.accuracy import assert_forward_error


def test_masked_mean_broadcasts_mask_and_handles_all_zero_mask() -> None:
    """Broadcast masks match ``numpy.mean(where=...)`` and all-zero masks give zero grad (#171)."""
    values = jnp.arange(12, dtype=jnp.float32).reshape(4, 3)
    padded = values.at[2:, :].set(jnp.nan)
    mask = jnp.array([[1.0], [1.0], [0.0], [0.0]], dtype=jnp.float32)
    expected = float(
        np.mean(np.asarray(values), where=np.broadcast_to(np.asarray(mask) > 0, values.shape))
    )
    assert expected == 2.5

    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
        assert float(masked_mean(values, mask)) == expected
        assert float(jax.jit(masked_mean)(values, mask)) == expected

        grad_fn = jax.jit(jax.grad(lambda v: masked_mean(v, mask)))
        grad_val = grad_fn(values)
        expected_grad = np.broadcast_to(np.asarray(mask) > 0, values.shape).astype(np.float64) / 6.0
        assert_forward_error(grad_val, expected_grad, condition=1.0, what="masked_mean grad")

        _, jvp_val = jax.jvp(lambda v: masked_mean(v, mask), (values,), (jnp.ones_like(values),))
        assert_forward_error(jvp_val, np.float64(1.0), condition=1.0, what="masked_mean jvp")

        # All-zero mask: exact 0.0 value and exact 0.0 gradient under debug_nans.
        zero_mask = jnp.zeros((4, 1), dtype=jnp.float32)
        assert float(masked_mean(values, zero_mask)) == 0.0
        zero_grad = jax.jit(jax.grad(lambda v: masked_mean(v, zero_mask)))(values)
        assert bool(jnp.array_equal(zero_grad, jnp.zeros_like(values)))

        # Non-finite values at masked-out entries do not contaminate value or gradient.
        assert float(masked_mean(padded, mask)) == expected
        padded_grad = grad_fn(padded)
        assert_forward_error(
            padded_grad, expected_grad, condition=1.0, what="masked_mean masked-NaN grad"
        )

        # Axis reduction, keepdims, mask=None, vmap, and lax.scan.
        row_means = jax.jit(lambda v, m: masked_mean(v, m, axis=-1, keepdims=True))(values, mask)
        assert row_means.shape == (4, 1)
        assert bool(jnp.array_equal(row_means, jnp.array([[1.0], [4.0], [0.0], [0.0]])))
        assert float(masked_mean(values)) == 5.5
        assert float(masked_mean(jnp.zeros((0,), dtype=jnp.float32))) == 0.0

        batched_v = jnp.stack([values, values * jnp.float32(2.0)])
        batched_m = jnp.stack([mask, zero_mask])
        vmapped = jax.jit(jax.vmap(masked_mean))(batched_v, batched_m)
        assert bool(jnp.array_equal(vmapped, jnp.array([2.5, 0.0], dtype=jnp.float32)))
        _, scanned = jax.jit(
            lambda vs, ms: jax.lax.scan(
                lambda carry, pair: (carry, masked_mean(pair[0], pair[1])),
                jnp.zeros((), dtype=jnp.float32),
                (vs, ms),
            )
        )(batched_v, batched_m)
        assert bool(jnp.array_equal(scanned, vmapped))


@pytest.mark.parametrize("dtype", [jnp.float16, jnp.bfloat16])
def test_masked_mean_low_precision_large_count_does_not_overflow(dtype: jnp.dtype) -> None:
    """Counts above float16 max (65,504) accumulate in float32 without overflowing."""
    ones = jnp.ones((70_000,), dtype=dtype)
    all_true = jnp.ones((70_000,), dtype=jnp.bool_)
    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
        with_mask = masked_mean(ones, all_true)
        without_mask = masked_mean(ones)
        assert with_mask.dtype == dtype
        assert without_mask.dtype == dtype
        assert float(with_mask) == 1.0
        assert float(without_mask) == 1.0


@pytest.mark.parametrize("dtype", [jnp.float16, jnp.bfloat16])
@pytest.mark.parametrize("same_sign", [True, False], ids=["positive", "signed"])
def test_masked_mean_low_precision_matches_float64_reference(
    dtype: jnp.dtype,
    same_sign: bool,
) -> None:
    """float16 and bfloat16 accumulate in float32 and satisfy the mean condition bound."""
    raw = jax.random.normal(jax.random.key(11), (64, 512, 32), dtype=jnp.float32)
    values = (jnp.abs(raw) if same_sign else raw).astype(dtype)
    mask = jax.random.uniform(jax.random.key(12), (64, 512, 1)) < 0.7
    vals_64 = np.asarray(values, dtype=np.float64)
    mask_bc = np.broadcast_to(np.asarray(mask, dtype=bool), vals_64.shape)
    ref_64 = float(np.mean(vals_64, where=mask_bc))
    cond = (
        1.0
        if same_sign
        else max(
            1.0,
            float(
                np.sum(np.abs(vals_64), where=mask_bc) / abs(float(np.sum(vals_64, where=mask_bc)))
            ),
        )
    )

    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
        eager = masked_mean(values, mask)
        jitted = jax.jit(masked_mean)(values, mask)
        assert eager.dtype == dtype
        assert jitted.dtype == dtype
        assert_forward_error(eager, np.float64(ref_64), condition=cond, what=f"eager {dtype}")
        assert_forward_error(jitted, np.float64(ref_64), condition=cond, what=f"jit {dtype}")


def test_masked_mean_float16_all_zero_mask_value_and_grad() -> None:
    """All-zero mask in float16 returns exact 0.0 and exact 0.0 gradient under debug_nans."""
    values = jnp.arange(12, dtype=jnp.float16).reshape(4, 3)
    zero_mask = jnp.zeros((4, 1), dtype=jnp.bool_)
    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
        val = masked_mean(values, zero_mask)
        assert val.dtype == jnp.float16
        assert float(val) == 0.0
        grad_val = jax.jit(jax.grad(lambda v: masked_mean(v, zero_mask)))(values)
        assert grad_val.dtype == jnp.float16
        assert bool(jnp.array_equal(grad_val, jnp.zeros_like(values)))
