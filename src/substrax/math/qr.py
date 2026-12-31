"""Reduced QR factorization whose derivative rules preserve full matrix-product precision.

In JAX 0.12.1, ``_thin_qr_jvp`` and ``qr_jvp_rule`` in ``jax/_src/lax/linalg.py`` form their
matrix products with plain ``@`` rather than stating ``Precision.HIGHEST``, so ``float32``
derivatives silently fall back to TF32 on NVIDIA GPUs. A ``jax.default_matmul_precision("highest")``
context manager around ``jnp.linalg.qr`` does not cover ``grad(jit(f))``, ``grad(checkpoint(f))``,
``grad`` through a ``scan`` body, or higher-order derivatives because JAX traces the JVP rule
after that context has exited.

:func:`qr` wraps reduced ``jnp.linalg.qr`` with a ``custom_jvp`` rule using the same differentiation
formulas as ``_thin_qr_jvp`` and ``qr_jvp_rule`` (Townsend 2016) with explicit
``jax.lax.Precision.HIGHEST`` on every matrix product. Calling :func:`qr` recursively inside its
own JVP preserves full precision through higher-order derivatives as well. This wrapper can be
removed once upstream JAX states full precision in ``_thin_qr_jvp`` and ``qr_jvp_rule``.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from substrax.math.dtypes import working_float_dtype


_MIN_MATRIX_NDIM = 2
_matmul = functools.partial(jnp.matmul, precision=jax.lax.Precision.HIGHEST)


def _adjoint(x: jax.Array) -> jax.Array:
    """Return the conjugate transpose of the trailing two axes."""
    return jnp.swapaxes(x, -1, -2).conj()


def _thin_qr_jvp(q: jax.Array, r: jax.Array, da: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Full-precision JVP for reduced QR of ``(..., m, n)`` matrices with ``m >= n``."""
    s = jax.lax.linalg.triangular_solve(r, da)
    c = _matmul(_adjoint(q), s)
    lower = jnp.tril(c, -1)
    omega = lower - _adjoint(lower)
    if jnp.iscomplexobj(c):
        n = r.shape[-1]
        eye = jnp.eye(n, dtype=c.dtype)
        omega = omega + eye * (c - c.real.astype(c.dtype))
    # When Q is square (m == n, including the m x m block of wide inputs), Q Q^H = I so
    # Q (omega - c) + s = Q omega identically, avoiding O(cond(R)) cancellation per AD order.
    dq = _matmul(q, omega) if q.shape[-2] == q.shape[-1] else _matmul(q, omega - c) + s
    dr = _matmul(c - omega, r)
    return dq, dr


@jax.custom_jvp
def _qr_core(a: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Reduced QR on working floating/complex arrays with full-precision derivatives."""
    q, r = jnp.linalg.qr(a)
    return q, r


def _qr_core_jvp(
    primals: tuple[jax.Array],
    tangents: tuple[jax.Array],
) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    """JVP rule matching JAX's ``_thin_qr_jvp`` / ``qr_jvp_rule`` at ``Precision.HIGHEST``."""
    (a,), (da,) = primals, tangents
    m, n = a.shape[-2:]
    q, r = _qr_core(a)
    if m < n:
        dq, dr1 = _thin_qr_jvp(q, r[..., :, :m], da[..., :, :m])
        dr2 = _matmul(_adjoint(dq), a[..., :, m:]) + _matmul(_adjoint(q), da[..., :, m:])
        return (q, r), (dq, jnp.concatenate([dr1, dr2], axis=-1))
    dq, dr = _thin_qr_jvp(q, r, da)
    return (q, r), (dq, dr)


_qr_core.defjvp(_qr_core_jvp)


def qr(a: ArrayLike) -> tuple[jax.Array, jax.Array]:
    """Compute reduced QR factorization whose derivatives state ``Precision.HIGHEST``.

    In JAX 0.12.1, ``_thin_qr_jvp`` and ``qr_jvp_rule`` in ``jax/_src/lax/linalg.py`` use plain
    ``@`` without specifying precision, causing ``float32`` derivatives on NVIDIA GPUs to run at
    TF32 precision even when ``jnp.linalg.qr`` is wrapped in a ``default_matmul_precision``
    context under ``grad(jit(f))``, ``grad(checkpoint(f))``, ``scan``, or Hessian-vector products.
    This function implements the same reduced QR derivative formulas with
    ``jax.lax.Precision.HIGHEST`` on every matrix product and calls itself inside its JVP rule so
    higher-order derivatives also retain full precision. Remove this wrapper once upstream JAX
    states precision in ``_thin_qr_jvp`` and ``qr_jvp_rule``.

    Args:
        a: Input matrix or batch of matrices with shape ``(..., m, n)``. Integer and narrow
            floating-point inputs (``float16``, ``bfloat16``) are promoted via
            :func:`~substrax.math.working_float_dtype`; ``float64`` and ``complex128`` inputs are
            preserved when ``jax.enable_x64(True)`` is active.

    Returns:
        Tuple ``(q, r)`` matching reduced ``jnp.linalg.qr(a)`` with shapes
        ``(..., m, k)`` and ``(..., k, n)`` where ``k = min(m, n)``.

    Raises:
        ValueError: If ``a`` has fewer than 2 dimensions.
    """
    arr = jnp.asarray(a)
    if arr.ndim < _MIN_MATRIX_NDIM:
        msg = f"qr requires arrays with at least 2 dimensions, got shape {arr.shape}"
        raise ValueError(msg)
    dtype = working_float_dtype(arr)
    mat = arr if arr.dtype == dtype else arr.astype(dtype)
    return _qr_core(mat)


__all__ = ["qr"]
