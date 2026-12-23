"""Tests for shared differentiable SPD matrix functions in ``substrax.math``."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from substrax.math import matrix_inv_sqrtm, matrix_log_spd, matrix_sqrtm
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number


def _rot_matrix(dim: int = 3) -> jax.Array:
    """Deterministic orthogonal matrix for constructing non-diagonal SPD test matrices."""
    rng = np.random.default_rng(7)
    q_mat, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    return jnp.asarray(q_mat, dtype=jnp.float64)


def _spd_from_eigs(eigs: tuple[float, ...]) -> jax.Array:
    """Build a symmetric matrix ``Q diag(eigs) Q^T`` in float64."""
    q_mat = _rot_matrix(len(eigs))
    lam = jnp.asarray(eigs, dtype=jnp.float64)
    mat = (q_mat * lam[None, :]) @ q_mat.T
    return 0.5 * (mat + mat.T)


@pytest.mark.parametrize(
    ("name", "op", "scalar_fn"),
    [
        ("sqrtm", matrix_sqrtm, np.sqrt),
        ("inv_sqrtm", matrix_inv_sqrtm, lambda x: 1.0 / np.sqrt(x)),
        ("log_spd", matrix_log_spd, np.log),
    ],
)
@pytest.mark.parametrize(
    "eigs",
    [
        (0.5, 1.5, 3.0),  # 0 floored, distinct
        (0.02, 1.2, 3.5),  # 1 floored
        (0.01, 0.03, 2.5),  # 2 floored, distinct
        (0.02, 0.02, 2.5),  # 2 floored, repeated
        (2.0, 2.0, 2.0),  # repeated active (2I)
        (2.0, 2.0, 1.0),  # repeated active + distinct active
    ],
)
def test_spd_operators_check_grads_orders_1_2_3_and_forward_accuracy(
    name: str,
    op: Callable[..., jax.Array],
    scalar_fn: Callable[[Any], np.ndarray],
    eigs: tuple[float, ...],
) -> None:
    """``check_grads`` passes at orders 1, 2, and 3 across floored and repeated spectra."""
    eps = 0.1
    with jax.enable_x64(True):
        mat = _spd_from_eigs(eigs)
        q_np = np.asarray(_rot_matrix(len(eigs)), dtype=np.float64)
        ref_eigs = np.maximum(np.asarray(eigs, dtype=np.float64), eps)
        ref = (q_np * scalar_fn(ref_eigs)[None, :]) @ q_np.T

        def sym_op(x: jax.Array) -> jax.Array:
            return op(0.5 * (x + x.T), eps=eps)

        out = sym_op(mat)
        kappa = mixed_condition_number(sym_op, mat)
        assert_forward_error(out, ref, condition=kappa, what=f"{name} eigs={eigs}")

        # Verify orders 1, 2, and 3 in forward and reverse mode.
        check_grads(sym_op, (mat,), order=3, modes=("fwd", "rev"), eps=1e-5, atol=1e-4, rtol=1e-4)


def test_spd_log_three_loewner_regions_transforms_and_single_eigh_cheap_primal() -> None:
    """Cover all three Loewner regions for ``log``, batching, strict flags, and single ``eigh``."""
    with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
        # Small gap (|t| < 1e-3), mid gap (1e-3 <= |t| < 0.5), wide gap (|t| >= 0.5).
        mat_regions = _spd_from_eigs((1.0, 1.0 + 1e-4, 1.5, 20.0))
        q_np = np.asarray(_rot_matrix(4), dtype=np.float64)
        ref_log = (q_np * np.log(np.array([1.0, 1.0 + 1e-4, 1.5, 20.0]))[None, :]) @ q_np.T
        got_log = jax.jit(matrix_log_spd)(mat_regions)
        kappa = mixed_condition_number(lambda x: matrix_log_spd(0.5 * (x + x.T)), mat_regions)
        assert_forward_error(got_log, ref_log, condition=kappa, what="matrix_log_spd 3-region")

        # Batched vmap vs direct batched call parity and strict debug_infs.
        with jax.debug_infs(True):
            batch = jnp.stack([_spd_from_eigs((0.5, 1.5, 3.0)), _spd_from_eigs((0.02, 1.2, 2.5))])
            for op in (matrix_sqrtm, matrix_inv_sqrtm, matrix_log_spd):
                direct = jax.jit(lambda x, f=op: f(x, eps=0.1))(batch)
                mapped = jax.jit(jax.vmap(lambda x, f=op: f(x, eps=0.1)))(batch)
                assert_forward_error(
                    direct,
                    np.asarray(mapped),
                    condition=10.0,
                    what=f"{op.__name__} batch vs vmap",
                )

                # Single syevd eigendecomposition in primal and gradient compiled HLO.
                sample = batch[0]
                primal_hlo = (
                    jax.jit(lambda x, f=op: f(x, eps=0.1)).lower(sample).compile().as_text()
                )
                grad_hlo = (
                    jax.jit(jax.grad(lambda x, f=op: jnp.sum(f(x, eps=0.1))))
                    .lower(sample)
                    .compile()
                    .as_text()
                )
                assert primal_hlo is not None
                assert grad_hlo is not None
                primal_syevd = sum(
                    1 for ln in primal_hlo.splitlines() if "custom-call(" in ln and "syevd" in ln
                )
                grad_syevd = sum(
                    1 for ln in grad_hlo.splitlines() if "custom-call(" in ln and "syevd" in ln
                )
                assert primal_syevd == 1
                assert grad_syevd == 1

    # Non-square rejection.
    with pytest.raises(ValueError, match="square matrices"):
        matrix_sqrtm(jnp.ones((2, 3), dtype=jnp.float32))
