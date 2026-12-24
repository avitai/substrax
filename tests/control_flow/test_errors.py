"""Tests for runtime error checks exported from ``substrax.control_flow``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

import substrax.control_flow as cf
from substrax.control_flow import branched_error_if, error_if
from substrax.control_flow.errors import (
    branched_error_if as errors_branched_error_if,
    error_if as errors_error_if,
)


def test_control_flow_exports_error_if_and_branched_error_if() -> None:
    """``error_if`` and ``branched_error_if`` are public package exports (#173)."""
    assert "error_if" in cf.__all__
    assert "branched_error_if" in cf.__all__
    assert cf.error_if is errors_error_if
    assert cf.branched_error_if is errors_branched_error_if


def test_error_if_composes_under_eager_jit_vmap_grad_and_cond() -> None:
    """``error_if`` raises on true predicates and preserves values/grads on false predicates."""
    x = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)

    def _checked(arr: jax.Array) -> jax.Array:
        return error_if(arr, jnp.any(arr < 0.0), "values must be non-negative")

    # Eager, jit, vmap, cond, and grad pass-through on valid input.
    assert bool(jnp.array_equal(_checked(x), x))
    assert bool(jnp.array_equal(jax.jit(_checked)(x), x))
    batch = jnp.stack([x, x + 1.0])
    assert bool(jnp.array_equal(jax.jit(jax.vmap(_checked))(batch), batch))
    cond_out = jax.jit(lambda z: jax.lax.cond(True, _checked, lambda y: y, z))(x)
    assert bool(jnp.array_equal(cond_out, x))
    grad_out = jax.jit(jax.grad(lambda z: jnp.sum(_checked(z) ** 2)))(x)
    assert bool(jnp.array_equal(grad_out, 2.0 * x))

    # Eager and jitted failure raise with the configured message.
    run_time_errors = (jax.errors.JaxRuntimeError, ValueError)
    bad = jnp.array([1.0, -0.5, 3.0], dtype=jnp.float32)
    with pytest.raises(run_time_errors, match="values must be non-negative"):
        _checked(bad)
    with pytest.raises(run_time_errors, match="values must be non-negative"):
        jax.block_until_ready(jax.jit(_checked)(bad))


def test_branched_error_if_selects_indexed_message_under_jit() -> None:
    """``branched_error_if`` selects the requested message and passes through when false."""
    msgs = ("first failure", "second failure")

    @jax.jit
    def _checked(val: jax.Array, idx: jax.Array) -> jax.Array:
        return branched_error_if(val, val < 0.0, idx, msgs)

    ok = _checked(jnp.float32(2.5), jnp.int32(0))
    assert float(ok) == 2.5
    with pytest.raises((jax.errors.JaxRuntimeError, ValueError), match="second failure"):
        jax.block_until_ready(_checked(jnp.float32(-1.0), jnp.int32(1)))
