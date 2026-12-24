"""Tests for shared PEP 357 integer validators in :mod:`substrax.validation`."""

from __future__ import annotations

import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from substrax.validation import validate_non_negative_int, validate_positive_int


def test_validation_module_imports_without_jax() -> None:
    """Importing ``substrax.validation`` loads neither ``jax`` nor ``numpy``."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, substrax.validation; "
            "assert 'jax' not in sys.modules; "
            "assert 'numpy' not in sys.modules",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_shared_int_validators_pep357_contract() -> None:
    """``validate_positive_int`` and ``validate_non_negative_int`` follow PEP 357 + bool guard."""
    for value in (3, np.int64(3), jnp.int32(3)):
        out_pos = validate_positive_int(value, "n")
        assert type(out_pos) is int
        assert out_pos == 3
        out_nonneg = validate_non_negative_int(value, "n")
        assert type(out_nonneg) is int
        assert out_nonneg == 3

    for zero_val in (0, np.int64(0), jnp.int32(0)):
        out_zero = validate_non_negative_int(zero_val, "n")
        assert type(out_zero) is int
        assert out_zero == 0
        with pytest.raises(ValueError, match="n"):
            validate_positive_int(zero_val, "n")

    for neg_val in (-1, np.int64(-2), jnp.int32(-3)):
        with pytest.raises(ValueError, match="n"):
            validate_positive_int(neg_val, "n")
        with pytest.raises(ValueError, match="n"):
            validate_non_negative_int(neg_val, "n")

    bad_types: tuple[object, ...] = (
        True,
        False,
        np.bool_(True),
        jnp.bool_(True),
        3.0,
        np.float32(3.0),
        "3",
        None,
        np.array([1, 2], dtype=np.int64),
        jnp.array([1, 2], dtype=jnp.int32),
    )
    for bad in bad_types:
        with pytest.raises(TypeError, match="n"):
            validate_positive_int(bad, "n")
        with pytest.raises(TypeError, match="n"):
            validate_non_negative_int(bad, "n")


def test_shared_int_validators_reject_jax_tracers_inside_jit() -> None:
    """Traced JAX integers are rejected with ``TypeError`` under ``jax.jit``."""

    @jax.jit
    def bad_pos(x: jax.Array) -> jax.Array:
        return jnp.asarray(validate_positive_int(x, "steps"))

    @jax.jit
    def bad_nonneg(x: jax.Array) -> jax.Array:
        return jnp.asarray(validate_non_negative_int(x, "offset"))

    with pytest.raises(TypeError):
        bad_pos(jnp.int32(3))
    with pytest.raises(TypeError):
        bad_nonneg(jnp.int32(0))


def test_shared_int_validators_require_name_argument() -> None:
    """``name`` is a required argument on both validators."""
    with pytest.raises(TypeError):
        validate_positive_int(3)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        validate_non_negative_int(0)  # type: ignore[call-arg]
