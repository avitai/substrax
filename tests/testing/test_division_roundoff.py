"""Tests for backend-aware division rounding bounds in ``substrax.testing.accuracy``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from substrax.testing.accuracy import division_roundoff, unit_roundoff


def test_cuda_float32_division_error_bound_is_documented_and_verified() -> None:
    """``division_roundoff`` models IEEE-754 on CPU and 1-ULP (2 u) float32 division on CUDA."""
    u32 = unit_roundoff(jnp.float32)
    u64 = unit_roundoff(jnp.float64)

    assert division_roundoff(jnp.float32, backend="cpu") == u32
    assert division_roundoff(jnp.float32, backend="gpu") == 2.0 * u32
    assert division_roundoff(jnp.float32, backend="cuda") == 2.0 * u32
    assert division_roundoff(jnp.float64, backend="gpu") == u64
    assert division_roundoff(jnp.float32) == division_roundoff(
        jnp.float32, backend=jax.default_backend()
    )

    a = jnp.linspace(1.0, 2.0, 1000, dtype=jnp.float32)
    b = jnp.linspace(1.5, 2.5, 1000, dtype=jnp.float32)
    got = jax.jit(lambda x, y: x / y)(a, b)
    ref64 = np.asarray(a, dtype=np.float64) / np.asarray(b, dtype=np.float64)
    rel_err = float(np.max(np.abs(np.asarray(got, dtype=np.float64) - ref64) / np.abs(ref64)))
    assert rel_err <= division_roundoff(jnp.float32)

    with pytest.raises(TypeError, match="floating-point"):
        division_roundoff(jnp.int32)
