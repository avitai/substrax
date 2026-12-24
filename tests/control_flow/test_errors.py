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

    # Eager calls raise JaxRuntimeError; cached jitted calls surface CpuCallback ValueError
    # wrapping _RunTimeCheckError (cold jitted calls raise JaxRuntimeError).
    runtime_errors = (jax.errors.JaxRuntimeError, ValueError)
    bad = jnp.array([1.0, -0.5, 3.0], dtype=jnp.float32)
    with pytest.raises(jax.errors.JaxRuntimeError, match="values must be non-negative"):
        _checked(bad)
    with pytest.raises(runtime_errors, match="values must be non-negative"):
        jax.block_until_ready(jax.jit(_checked)(bad))


@pytest.mark.parametrize("use_jit", [False, True])
def test_error_if_array_predicate_preserves_message_eager_jit_and_vmap(use_jit: bool) -> None:
    """Non-scalar predicates report caller messages instead of internal-error strings."""
    x_ok = jnp.array([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float32)
    x_bad = jnp.array([[-1.0, 2.0], [3.0, -4.0]], dtype=jnp.float32)

    def _checked(arr: jax.Array) -> jax.Array:
        return error_if(arr, arr < 0.0, "neg")

    fn = jax.jit(_checked) if use_jit else _checked
    assert bool(jnp.array_equal(fn(x_ok), x_ok))
    assert bool(jnp.array_equal(jax.grad(lambda a: jnp.sum(fn(a)))(x_ok), jnp.ones_like(x_ok)))
    expected_exc: type[Exception] | tuple[type[Exception], ...] = (
        (jax.errors.JaxRuntimeError, ValueError) if use_jit else jax.errors.JaxRuntimeError
    )
    with pytest.raises(expected_exc, match=r"Batch index \(0, 0\) had error:\s*neg"):
        jax.block_until_ready(fn(x_bad))
    with pytest.raises((jax.errors.JaxRuntimeError, ValueError), match="neg"):
        jax.block_until_ready(jax.vmap(fn)(x_bad))


@pytest.mark.parametrize("scalar_pred", [True, False])
def test_branched_error_if_selects_indexed_message_under_jit(scalar_pred: bool) -> None:
    """``branched_error_if`` selects the requested message for scalar and array predicates."""
    msgs = ("first failure", "second failure")

    @jax.jit
    def _checked(val: jax.Array, idx: jax.Array) -> jax.Array:
        pred = jnp.any(val < 0.0) if scalar_pred else (val < 0.0)
        return branched_error_if(val, pred, idx, msgs)

    ok_val = jnp.float32(2.5) if scalar_pred else jnp.array([[2.5, 1.0], [3.0, 4.0]])
    bad_val = jnp.float32(-1.0) if scalar_pred else jnp.array([[2.5, -1.0], [3.0, 4.0]])
    ok = _checked(ok_val, jnp.int32(0))
    assert bool(jnp.array_equal(ok, ok_val))
    with pytest.raises((jax.errors.JaxRuntimeError, ValueError), match="second failure"):
        jax.block_until_ready(_checked(bad_val, jnp.int32(1)))


def test_error_if_raises_value_error_at_trace_time_without_arrays() -> None:
    """``branched_error_if`` raises ``ValueError`` when ``x`` contains no arrays."""
    with pytest.raises(ValueError, match="No arrays to thread error on to"):
        error_if({"static": "only"}, jnp.bool_(True), "unused")
