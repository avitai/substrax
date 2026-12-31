"""Zero-matrix-safe symmetric and Hermitian eigendecomposition for JAX.

On NVIDIA GPUs, cuSOLVER's ``syevd`` / ``heevd`` eigensolvers can read uninitialized workspace
memory when given an all-zero matrix, returning ``NaN`` whenever that allocator memory previously
held ``NaN`` or infinity (https://github.com/cupy/cupy/issues/6539; related ``eigh`` ``NaN``
shift workaround in https://github.com/jax-ml/jax/issues/32641). :func:`eigh` prevents any
all-zero slice from reaching the backend solver by shifting zero matrices by the identity matrix
and subtracting the shift from the returned eigenvalues, leaving nonzero inputs bitwise identical.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from substrax.math.dtypes import working_float_dtype


_MIN_MATRIX_NDIM = 2


def _prepare_eigh_input(
    a: ArrayLike,
    *,
    symmetrize_input: bool,
    implementation: jax.lax.linalg.EighImplementation | None,
    solver: Callable[[jax.Array], tuple[jax.Array, jax.Array]] | None,
) -> jax.Array:
    """Validate arguments, promote to working float/complex dtype, and optionally symmetrize."""
    arr = jnp.asarray(a)
    if arr.ndim < _MIN_MATRIX_NDIM or arr.shape[-1] != arr.shape[-2]:
        msg = f"eigh requires square matrices with shape (..., n, n), got {arr.shape}"
        raise ValueError(msg)
    if solver is not None and implementation is not None:
        msg = "eigh cannot accept both implementation and solver"
        raise ValueError(msg)

    dtype = working_float_dtype(arr)
    mat = arr if arr.dtype == dtype else arr.astype(dtype)
    if symmetrize_input:
        half = jnp.asarray(0.5, dtype=dtype)
        return half * (mat + jnp.swapaxes(mat, -1, -2).conj())
    return mat


def eigh(  # noqa: DOC502  # ValueError raised by _prepare_eigh_input
    a: ArrayLike,
    *,
    lower: bool = True,
    symmetrize_input: bool = True,
    implementation: jax.lax.linalg.EighImplementation | None = None,
    solver: Callable[[jax.Array], tuple[jax.Array, jax.Array]] | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Compute eigenvalues and eigenvectors of a symmetric or Hermitian matrix safely at zero.

    On NVIDIA GPUs, cuSOLVER ``syevd`` / ``heevd`` can return ``NaN`` for an all-zero matrix
    because the solver reads workspace memory it has not written; if that buffer previously held
    ``NaN`` or infinity, the output becomes ``NaN`` (https://github.com/cupy/cupy/issues/6539;
    see also https://github.com/jax-ml/jax/issues/32641). To prevent any all-zero matrix from
    reaching the eigensolver, each zero slice is shifted by ``I`` before solving and ``1`` is
    subtracted from its eigenvalues afterwards. Nonzero slices add ``0 * I`` and subtract ``0``,
    preserving bitwise equality with ``jax.lax.linalg.eigh``.

    Args:
        a: Symmetric (real) or Hermitian (complex) matrix or batch with shape ``(..., n, n)``.
            Integer and narrow floating-point dtypes (``float16``, ``bfloat16``) are promoted via
            :func:`~substrax.math.working_float_dtype`.
        lower: When ``symmetrize_input`` is ``False``, select the lower (``True``) or upper
            (``False``) triangle for the backend solver.
        symmetrize_input: When ``True``, symmetrize ``0.5 * (a + a^H)`` before testing for zero
            and invoking the solver.
        implementation: Optional ``jax.lax.linalg.EighImplementation`` solver choice (such as
            ``EighImplementation.QR``). Cannot be combined with ``solver``.
        solver: Optional callable ``mat -> (eigenvalues, eigenvectors)`` overriding
            ``jax.lax.linalg.eigh`` (primarily for injecting a stand-in solver in tests). Cannot
            be combined with ``implementation``.

    Returns:
        Tuple ``(eigenvalues, eigenvectors)`` matching ``jax.numpy.linalg.eigh``, where
        ``eigenvalues`` has real floating dtype and shape ``(..., n)`` in ascending order and
        ``eigenvectors`` has shape ``(..., n, n)`` with normalized columns.

    Raises:
        ValueError: If ``a`` has fewer than 2 dimensions, non-square trailing axes, or if both
            ``implementation`` and ``solver`` are provided.
    """
    mat = _prepare_eigh_input(
        a,
        symmetrize_input=symmetrize_input,
        implementation=implementation,
        solver=solver,
    )
    dtype = mat.dtype
    n = mat.shape[-1]
    zero_val = jnp.zeros((), dtype=dtype)
    zero_shift = jnp.all(mat == zero_val, axis=(-2, -1), keepdims=True).astype(dtype)
    shifted = mat + zero_shift * jnp.eye(n, dtype=dtype)

    if solver is None:
        eigvecs, eigvals = jax.lax.linalg.eigh(
            shifted,
            lower=lower,
            symmetrize_input=False,
            implementation=implementation,
        )
    else:
        eigvals, eigvecs = solver(shifted)

    eigvals = eigvals - zero_shift[..., 0].real
    return eigvals, eigvecs


__all__ = ["eigh"]
