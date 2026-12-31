"""Zero-matrix-safe symmetric and Hermitian eigendecomposition for JAX.

On NVIDIA GPUs with CUDA 12 (cuSOLVER 11.7.5.82; not reproduced on the same card with CUDA 13 /
cuSOLVER 12.4.2.4), cuSOLVER's ``syevd`` / ``heevd`` eigensolvers can read uninitialized workspace
memory when the triangle read by the solver is all zero, returning ``NaN`` whenever that allocator
memory previously held ``NaN`` or infinity (https://github.com/cupy/cupy/issues/6539; related
``eigh`` ``NaN`` shift workaround in https://github.com/jax-ml/jax/issues/32641). :func:`eigh`
prevents any zero-triangle slice from reaching the backend solver by shifting those slices by the
identity matrix and subtracting the solver's own stopped-gradient eigenvalues afterwards, leaving
nonzero inputs bitwise identical.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from substrax.math.dtypes import working_float_dtype


_MIN_MATRIX_NDIM = 2


def _prepare_eigh_input(a: ArrayLike, *, symmetrize_input: bool) -> jax.Array:
    """Validate square rank, promote to working float/complex dtype, and optionally symmetrize."""
    arr = jnp.asarray(a)
    if arr.ndim < _MIN_MATRIX_NDIM or arr.shape[-1] != arr.shape[-2]:
        msg = f"eigh requires square matrices with shape (..., n, n), got {arr.shape}"
        raise ValueError(msg)

    dtype = working_float_dtype(arr)
    mat = arr if arr.dtype == dtype else arr.astype(dtype)
    if symmetrize_input:
        half = jnp.asarray(0.5, dtype=dtype)
        return half * (mat + jnp.swapaxes(mat, -1, -2).conj())
    return mat


def _eigh_with_solver(
    a: ArrayLike,
    *,
    lower: bool = True,
    symmetrize_input: bool = True,
    implementation: jax.lax.linalg.EighImplementation | None = None,
    solver: Callable[[jax.Array], tuple[jax.Array, jax.Array]] | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Run zero-triangle-guarded ``eigh``, accepting a private stand-in ``solver`` for tests."""
    mat = _prepare_eigh_input(a, symmetrize_input=symmetrize_input)
    dtype = mat.dtype
    n = mat.shape[-1]
    triangle = jnp.tril(mat) if lower else jnp.triu(mat)
    is_zero = jnp.all(triangle == jnp.zeros((), dtype=dtype), axis=(-2, -1), keepdims=True)
    shifted = mat + is_zero.astype(dtype) * jnp.eye(n, dtype=dtype)

    if solver is None:
        eigvecs, eigvals = jax.lax.linalg.eigh(
            shifted,
            lower=lower,
            symmetrize_input=False,
            implementation=implementation,
        )
    else:
        eigvals, eigvecs = solver(shifted)

    shift = jnp.where(is_zero[..., 0], jax.lax.stop_gradient(eigvals), jnp.zeros_like(eigvals))
    return eigvals - shift, eigvecs


def eigh(  # noqa: DOC502  # ValueError raised by _prepare_eigh_input
    a: ArrayLike,
    *,
    lower: bool = True,
    symmetrize_input: bool = True,
    implementation: jax.lax.linalg.EighImplementation | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Compute eigenvalues and eigenvectors of a symmetric or Hermitian matrix safely at zero.

    On NVIDIA GPUs with CUDA 12 (cuSOLVER 11.7.5.82; not reproduced on the same card with CUDA 13
    / cuSOLVER 12.4.2.4), cuSOLVER ``syevd`` / ``heevd`` can return ``NaN`` whenever the matrix
    triangle read by the solver is all zero because the solver reads workspace memory it has not
    written; if that buffer previously held ``NaN`` or infinity, the output becomes ``NaN``
    (https://github.com/cupy/cupy/issues/6539; see also https://github.com/jax-ml/jax/issues/32641).
    This guard can be removed once CUDA 12 / cuSOLVER 11.7.5.82 support ends.

    To prevent any all-zero read triangle from reaching the eigensolver, each zero slice is shifted
    by ``I`` before solving and the solver's own stopped-gradient eigenvalues are subtracted
    afterwards (giving exact ``0.0`` even when a small-matrix GPU Jacobi solver returns
    ``1 - 2**-24`` for ``I``, while preserving the derivative of the solve). Nonzero slices add
    ``0 * I`` and subtract ``0``, preserving bitwise equality with ``jax.lax.linalg.eigh``.

    Args:
        a: Symmetric (real) or Hermitian (complex) matrix or batch with shape ``(..., n, n)``.
            Integer and narrow floating-point dtypes (``float16``, ``bfloat16``) are promoted via
            :func:`~substrax.math.working_float_dtype`.
        lower: When ``symmetrize_input`` is ``False``, select the lower (``True``) or upper
            (``False``) triangle for both the zero-triangle check and the backend solver.
        symmetrize_input: When ``True``, symmetrize ``0.5 * (a + a^H)`` before testing for zero
            and invoking the solver.
        implementation: Optional ``jax.lax.linalg.EighImplementation`` solver choice (such as
            ``EighImplementation.QR``).

    Returns:
        Tuple ``(eigenvalues, eigenvectors)`` matching ``jax.numpy.linalg.eigh``, where
        ``eigenvalues`` has real floating dtype and shape ``(..., n)`` in ascending order and
        ``eigenvectors`` has shape ``(..., n, n)`` with normalized columns.

    Raises:
        ValueError: If ``a`` has fewer than 2 dimensions or non-square trailing axes.
    """
    return _eigh_with_solver(
        a,
        lower=lower,
        symmetrize_input=symmetrize_input,
        implementation=implementation,
    )


__all__ = ["eigh"]
