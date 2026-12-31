"""Accurate batched singular values for JAX across GPU, CPU, and TPU backends.

On CUDA and ROCm, JAX's default ``jnp.linalg.svd`` dispatches matrices up to ``1024 x 1024`` to
the Jacobi solver (``gesvdj``), which loses accuracy on large singular values without signalling
an error. :func:`singular_values` avoids ``gesvdj`` on GPU backends by embedding an ``m x n``
matrix ``A`` into the ``(m + n) x (m + n)`` Jordan-Wielandt cyclic symmetric (or Hermitian)
matrix ``[[0, A], [A^H, 0]]`` (Marques, Demmel, and Vasconcelos 2020,
https://doi.org/10.1145/3361746) and computing its eigenvalues with
``jax.lax.linalg.eigh(..., implementation=EighImplementation.QR, symmetrize_input=False)``,
which is accurate and batched on CUDA. CPU and TPU keep
``jax.lax.linalg.svd(..., compute_uv=False)``.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from substrax.math.dtypes import working_float_dtype
from substrax.math.eigh import eigh


_MIN_MATRIX_NDIM = 2
_values = functools.partial(jax.lax.linalg.svd, compute_uv=False)


def _values_by_embedding(a: jax.Array) -> jax.Array:
    """Compute singular values via the cyclic symmetric embedding ``[[0, A], [A^H, 0]]``."""
    m, n = a.shape[-2:]
    batch = a.shape[:-2]
    top = jnp.concatenate([jnp.zeros((*batch, m, m), dtype=a.dtype), a], axis=-1)
    bottom = jnp.concatenate(
        [jnp.swapaxes(a, -1, -2).conj(), jnp.zeros((*batch, n, n), dtype=a.dtype)],
        axis=-1,
    )
    eigvals, _ = eigh(
        jnp.concatenate([top, bottom], axis=-2),
        implementation=jax.lax.linalg.EighImplementation.QR,
        symmetrize_input=False,
    )
    return jnp.maximum(
        jnp.flip(eigvals, -1)[..., : min(m, n)],
        jnp.zeros((), dtype=eigvals.dtype),
    )


def singular_values(a: ArrayLike) -> jax.Array:
    """Return singular values of ``a`` in descending order, accurate and batched on GPUs.

    On CUDA and ROCm, ``jnp.linalg.svd`` routes matrices up to ``1024 x 1024`` through the Jacobi
    SVD solver (``gesvdj``), whose largest singular values can be far less accurate than CPU in
    both ``float32`` and ``float64``. To avoid ``gesvdj`` while keeping batched execution on GPU,
    this function selects via ``jax.lax.platform_dependent``:

    - **CUDA and ROCm:** embeds each ``m x n`` matrix ``A`` into the ``(m + n) x (m + n)``
      Jordan-Wielandt cyclic symmetric (or Hermitian for complex input) matrix
      ``[[0, A], [A^H, 0]]`` and calls ``jax.lax.linalg.eigh`` with
      ``EighImplementation.QR`` and ``symmetrize_input=False`` (as used in LAPACK ``DBDSVDX``;
      Marques, Demmel, and Vasconcelos 2020, https://doi.org/10.1145/3361746). Unlike forming
      ``A^T A``, this embedding does not square the condition number, and its nonnegative
      eigenvalues are the singular values of ``A``.
    - **CPU, TPU, and other backends:** calls ``jax.lax.linalg.svd(..., compute_uv=False)``,
      since QR eigensolvers are not available on TPU and the CPU default is already accurate.

    Limitations:
        - **Relative error scale:** the error of the cyclic embedding is bounded relative to the
          largest singular value ``s_max`` (not relative to each individual singular value).
          Callers that inspect only the smallest singular value of ill-conditioned matrices should
          keep ``jnp.linalg.svd``.
        - **Memory:** the embedded ``(m + n) x (m + n)`` matrix uses roughly four times the
          memory of a square input (``(m + n)^2`` elements per matrix).
        - **Second-order derivatives:** first-order gradients are finite under
          ``jax.debug_nans(True)`` across square, tall, wide, batched, zero, repeated, and
          rank-deficient inputs. Hessian-vector products are non-finite on matrices with repeated
          singular values or zero matrices, matching ``jnp.linalg.svd``.

    Args:
        a: Input matrix or batch of matrices with shape ``(..., m, n)``. Integer and narrow
            floating-point inputs (``float16``, ``bfloat16``) are promoted via
            :func:`~substrax.math.working_float_dtype`; ``float64`` and ``complex128`` inputs are
            preserved when ``jax.enable_x64(True)`` is active.

    Returns:
        Real floating-point array of singular values in descending order with shape
        ``(..., min(m, n))``.

    Raises:
        ValueError: If ``a`` has fewer than 2 dimensions.
    """
    arr = jnp.asarray(a)
    if arr.ndim < _MIN_MATRIX_NDIM:
        msg = f"singular_values requires arrays with at least 2 dimensions, got shape {arr.shape}"
        raise ValueError(msg)
    dtype = working_float_dtype(arr)
    mat = arr if arr.dtype == dtype else arr.astype(dtype)
    return jax.lax.platform_dependent(
        mat,
        cuda=_values_by_embedding,
        rocm=_values_by_embedding,
        default=_values,
    )


__all__ = ["singular_values"]
