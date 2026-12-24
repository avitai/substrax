"""Differentiable symmetric positive-definite (SPD) matrix functions with degenerate-safe AD.

All three spectral operators (``matrix_sqrtm``, ``matrix_inv_sqrtm``, ``matrix_log_spd``)
evaluate ``U diag(f(max(lambda, eps))) U^T`` in one matrix multiply on the value path from a
single ``stop_gradient`` eigendecomposition, and compute first- and arbitrary-order
derivatives through a single invertible ``jax.lax.custom_linear_solve`` sharing that same
eigendecomposition:

1. **First-order forward and reverse AD (4 matmuls on strictly SPD inputs):** the ``solve``
   callback applies the diagonally equilibrated shifted Daleckii-Krein operator
   ``U (K_eq * (U^T rhs U)) U^T`` where ``K_eq`` equals the exact divided-difference kernel on
   ``PP``, the equilibrated cross kernel ``((f(l_i) - f(eps)) / s) / (l_i - l_j)`` with
   ``s = max(|f(eps)|, 1)`` on ``PQ``/``QP``, and ``1`` on ``QQ``. Equilibrating by ``s`` keeps
   all blocks ``O(1)`` uniformly in ``eps`` (avoiding ``O(|f(eps)|)`` cancellation in
   higher-order AD at small ``eps`` such as ``inv_sqrt`` at ``1e-8``). When any eigenvalue is
   floored (skipped via ``jax.lax.cond`` whenever all eigenvalues exceed ``eps``), using
   ``Q y Q == Q ds Q`` recovers ``P y P + s (P y Q + Q y P) = s (P y + (P y)^T) - (2 s - 1) P y P``
   in 3 matmuls, yielding the exact Daleckii-Krein derivative within the same 7-matmul ceiling.
2. **Higher-order forward and reverse-then-forward AD:** the ``matvec`` callback of
   ``custom_linear_solve`` (never called on first-order value, JVP, or ``jax.grad``) encodes
   the exact symmetric inverse operator across ``PP`` (Lyapunov / ``S H M + M H S`` /
   ``D(expm)(L)``), ``PQ``/``QP`` (commutator composed with
   ``(P ((f(M) - f(eps) I) / s) P + Q)^{-1}``), and ``QQ`` (``Q H Q``) using the differentiable
   Riesz spectral projector ``P_+(A)``.

Because every ``jax.lax.custom_linear_solve`` satisfies ``matvec(solve(matvec, b)) == b``
identically, first-, second-, and higher-order forward- and reverse-mode derivatives are
exact away from the ``lambda == eps`` kink (including repeated active, repeated floored, and
mixed active/floored spectra), remain finite at the kink, and execute under
``jax.numpy_dtype_promotion("strict")``, ``jax.debug_nans(True)``, and
``jax.debug_infs(True)`` with at most one ``syevd`` call.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Literal

import jax
import jax.numpy as jnp
from jax.scipy.linalg import expm as _expm
from jax.typing import ArrayLike

from substrax.math.dtypes import working_float_dtype


_DEFAULT_EPS = 1e-8
_ARCTANH_SERIES_CUTOFF = 1e-3
_ARCTANH_DIRECT_CUTOFF = 0.5
_MIN_MATRIX_NDIM = 2
_SpectralKind = Literal["sqrt", "inv_sqrt", "log"]


def _validate_square_matrix(arr: jax.Array, name: str) -> None:
    """Validate that input has at least 2 dimensions and square trailing axes."""
    if arr.ndim < _MIN_MATRIX_NDIM or arr.shape[-1] != arr.shape[-2]:
        msg = f"{name} requires square matrices with shape (..., d, d), got {arr.shape}"
        raise ValueError(msg)


def _symmetrize(mat: jax.Array) -> jax.Array:
    """Project a square matrix (or batch of square matrices) onto the symmetric subspace."""
    return 0.5 * (mat + jnp.swapaxes(mat, -1, -2))


def _spectral_apply(eigvecs: jax.Array, kernel: jax.Array, rhs: jax.Array) -> jax.Array:
    """Apply a symmetric spectral Hadamard kernel ``U (K * (U^T R U)) U^T`` batch-safely."""
    with jax.default_matmul_precision("float32"):
        eigvecs_t = jnp.swapaxes(eigvecs, -1, -2)
        return eigvecs @ (kernel * (eigvecs_t @ rhs @ eigvecs)) @ eigvecs_t


@functools.partial(jax.custom_jvp, nondiff_argnums=(3,))
def _spd_active_projector(
    sym_mat: jax.Array, raw_vals: jax.Array, eigvecs: jax.Array, eps: float
) -> jax.Array:
    """Orthogonal Riesz spectral projector ``P_+`` onto eigenvalues strictly above ``eps``."""
    with jax.default_matmul_precision("float32"):
        dtype = sym_mat.dtype
        active = raw_vals > eps
        all_active = jnp.all(active, axis=-1, keepdims=True)[..., None]
        eye = jnp.eye(sym_mat.shape[-1], dtype=dtype)
        p_proj = (eigvecs * active.astype(dtype)[..., None, :]) @ jnp.swapaxes(eigvecs, -1, -2)
        return jnp.where(all_active, eye, p_proj)


def _spd_active_projector_jvp(
    eps: float,
    primals: tuple[jax.Array, jax.Array, jax.Array],
    tangents: tuple[jax.Array, jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """Arbitrary-order JVP of ``P_+(A)`` via the exact SPD commutator solve."""
    with jax.default_matmul_precision("float32"):
        sym_mat, raw_vals, eigvecs = primals
        ds, _, _ = tangents
        dtype = sym_mat.dtype
        active = raw_vals > eps
        eye = jnp.eye(sym_mat.shape[-1], dtype=dtype)
        p = _spd_active_projector(sym_mat, raw_vals, eigvecs, eps)
        q = eye - p

        # Block eigenvalues in the eigenbasis of A: 1 on (++, --) and |lambda_i - lambda_j| > 0
        # on (+-, -+). Zero-gap pairs within a cluster stay in same_block with kernel 1 and
        # zero RHS, avoiding division by small gaps even at repeated eigenvalues or the kink.
        same_block = (active[..., :, None] & active[..., None, :]) | (
            (~active[..., :, None]) & (~active[..., None, :])
        )
        abs_gap = jnp.abs(raw_vals[..., :, None] - raw_vals[..., None, :])
        one = jnp.ones((), dtype=dtype)
        safe_gap = jnp.where(same_block, one, abs_gap)
        inv_kernel = jnp.where(same_block, one, one / safe_gap)

        def _commutator_matvec(h: jax.Array) -> jax.Array:
            with jax.default_matmul_precision("float32"):
                comm = sym_mat @ h - h @ sym_mat
                return p @ h @ p + q @ h @ q + p @ comm @ q - q @ comm @ p

        rhs = p @ ds @ q + q @ ds @ p
        dp = jax.lax.custom_linear_solve(
            _commutator_matvec,
            rhs,
            solve=lambda _mv, r: _spectral_apply(eigvecs, inv_kernel, r),
            symmetric=True,
        )
        return p, dp


_spd_active_projector.defjvp(_spd_active_projector_jvp)


@jax.custom_jvp
def _interior_sqrt(m_mat: jax.Array, eigvals: jax.Array, eigvecs: jax.Array) -> jax.Array:
    """Smooth interior SPD square root sharing precomputed ``eigh`` of ``m_mat``."""
    del m_mat
    with jax.default_matmul_precision("float32"):
        return (eigvecs * jnp.sqrt(eigvals)[..., None, :]) @ jnp.swapaxes(eigvecs, -1, -2)


def _interior_sqrt_jvp(
    primals: tuple[jax.Array, jax.Array, jax.Array],
    tangents: tuple[jax.Array, jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """Arbitrary-order JVP solving ``X @ dX + dX @ X = dM`` on strictly PD ``M``."""
    with jax.default_matmul_precision("float32"):
        m_mat, eigvals, eigvecs = primals
        dm, _, _ = tangents
        ds = _symmetrize(dm)
        sqrt_vals = jnp.sqrt(eigvals)
        x = _interior_sqrt(m_mat, eigvals, eigvecs)
        kernel = 1.0 / (sqrt_vals[..., :, None] + sqrt_vals[..., None, :])

        def _lyapunov_matvec(h: jax.Array) -> jax.Array:
            with jax.default_matmul_precision("float32"):
                return x @ h + h @ x

        dx = jax.lax.custom_linear_solve(
            _lyapunov_matvec,
            ds,
            solve=lambda _mv, rhs: _spectral_apply(eigvecs, kernel, rhs),
            symmetric=True,
        )
        return x, dx


_interior_sqrt.defjvp(_interior_sqrt_jvp)


@jax.custom_jvp
def _interior_inv_sqrt(m_mat: jax.Array, eigvals: jax.Array, eigvecs: jax.Array) -> jax.Array:
    """Smooth interior SPD inverse square root sharing precomputed ``eigh`` of ``m_mat``."""
    del m_mat
    with jax.default_matmul_precision("float32"):
        return (eigvecs * (1.0 / jnp.sqrt(eigvals))[..., None, :]) @ jnp.swapaxes(eigvecs, -1, -2)


def _interior_inv_sqrt_jvp(
    primals: tuple[jax.Array, jax.Array, jax.Array],
    tangents: tuple[jax.Array, jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """Arbitrary-order JVP solving ``S @ dY + dY @ S = -Y @ dM @ Y`` with ``S = M^{1/2}``."""
    with jax.default_matmul_precision("float32"):
        m_mat, eigvals, eigvecs = primals
        dm, _, _ = tangents
        ds = _symmetrize(dm)
        sqrt_vals = jnp.sqrt(eigvals)
        y = _interior_inv_sqrt(m_mat, eigvals, eigvecs)
        sqrt_m = _interior_sqrt(m_mat, eigvals, eigvecs)
        kernel = 1.0 / (sqrt_vals[..., :, None] + sqrt_vals[..., None, :])
        rhs = _symmetrize(-(y @ ds @ y))

        def _lyapunov_matvec(h: jax.Array) -> jax.Array:
            with jax.default_matmul_precision("float32"):
                return sqrt_m @ h + h @ sqrt_m

        dy = jax.lax.custom_linear_solve(
            _lyapunov_matvec,
            rhs,
            solve=lambda _mv, r: _spectral_apply(eigvecs, kernel, r),
            symmetric=True,
        )
        return y, dy


_interior_inv_sqrt.defjvp(_interior_inv_sqrt_jvp)


@jax.custom_jvp
def _interior_log(m_mat: jax.Array, eigvals: jax.Array, eigvecs: jax.Array) -> jax.Array:
    """Smooth interior SPD matrix logarithm sharing precomputed ``eigh`` of ``m_mat``."""
    del m_mat
    with jax.default_matmul_precision("float32"):
        return (eigvecs * jnp.log(eigvals)[..., None, :]) @ jnp.swapaxes(eigvecs, -1, -2)


def _log_loewner_kernel(eigvals: jax.Array) -> jax.Array:
    """Three-region cancellation-free Daleckii-Krein kernel for ``log`` on strictly PD spectra."""
    dtype = eigvals.dtype
    log_e = jnp.log(eigvals)
    eig_diff = eigvals[..., :, None] - eigvals[..., None, :]
    eig_sum = eigvals[..., :, None] + eigvals[..., None, :]
    t = eig_diff / eig_sum
    abs_t = jnp.abs(t)
    small = abs_t < _ARCTANH_SERIES_CUTOFF
    wide = abs_t >= _ARCTANH_DIRECT_CUTOFF
    mid = (~small) & (~wide)
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    t2 = t * t
    poly = 1.0 + t2 * ((1.0 / 3.0) + t2 * ((1.0 / 5.0) + t2 * (1.0 / 7.0)))
    t_mid = jnp.where(mid, t, zero)
    t_mid_safe = jnp.where(mid, t, one)
    phi_mid = (2.0 * jnp.arctanh(t_mid) / t_mid_safe) / eig_sum
    phi_small = (2.0 * poly) / eig_sum
    diff_safe = jnp.where(wide, eig_diff, one)
    phi_wide = (log_e[..., :, None] - log_e[..., None, :]) / diff_safe
    return jnp.where(small, phi_small, jnp.where(wide, phi_wide, phi_mid))


def _interior_log_jvp(
    primals: tuple[jax.Array, jax.Array, jax.Array],
    tangents: tuple[jax.Array, jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """Arbitrary-order JVP inverting ``D(expm)(L)[dL] = dM`` on strictly PD ``M``."""
    with jax.default_matmul_precision("float32"):
        m_mat, eigvals, eigvecs = primals
        dm, _, _ = tangents
        ds = _symmetrize(dm)
        log_m = _interior_log(m_mat, eigvals, eigvecs)
        kernel = _log_loewner_kernel(eigvals)

        def _expm_jvp(h: jax.Array) -> jax.Array:
            with jax.default_matmul_precision("float32"):
                return jax.jvp(_expm, (log_m,), (h,))[1]

        dlog = jax.lax.custom_linear_solve(
            _expm_jvp,
            ds,
            solve=lambda _mv, rhs: _spectral_apply(eigvecs, kernel, rhs),
            symmetric=True,
        )
        return log_m, dlog


_interior_log.defjvp(_interior_log_jvp)


_SCALAR_FN: dict[_SpectralKind, Callable[[jax.Array], jax.Array]] = {
    "sqrt": jnp.sqrt,
    "inv_sqrt": lambda x: 1.0 / jnp.sqrt(x),
    "log": jnp.log,
}

_INTERIOR_OP: dict[_SpectralKind, Callable[[jax.Array, jax.Array, jax.Array], jax.Array]] = {
    "sqrt": _interior_sqrt,
    "inv_sqrt": _interior_inv_sqrt,
    "log": _interior_log,
}


def _dk_kernel_pp(m_vals: jax.Array, kind: _SpectralKind) -> jax.Array:
    """Cancellation-free Daleckii-Krein kernel on the active-active (``PP``) block."""
    one = jnp.ones((), dtype=m_vals.dtype)
    if kind == "sqrt":
        s = jnp.sqrt(m_vals)
        return one / (s[..., :, None] + s[..., None, :])
    if kind == "inv_sqrt":
        s = jnp.sqrt(m_vals)
        return -one / (s[..., :, None] * s[..., None, :] * (s[..., :, None] + s[..., None, :]))
    return _log_loewner_kernel(m_vals)


def _dk_kernel_shifted(
    raw_vals: jax.Array, eps: float, kind: _SpectralKind, scale: jax.Array
) -> jax.Array:
    """Invertible equilibrated Daleckii-Krein kernel (``K_pp``, ``K_pq / s``, ``1`` on ``QQ``)."""
    dtype = raw_vals.dtype
    one = jnp.ones((), dtype=dtype)
    eps_arr = jnp.asarray(eps, dtype=dtype)
    active = raw_vals > eps_arr
    m_vals = jnp.maximum(raw_vals, eps_arr)
    same_q = (~active[..., :, None]) & (~active[..., None, :])
    both_p = active[..., :, None] & active[..., None, :]
    cross = active[..., :, None] ^ active[..., None, :]
    fa = _SCALAR_FN[kind](m_vals)
    diff_lam = raw_vals[..., :, None] - raw_vals[..., None, :]
    safe_diff = jnp.where(cross, diff_lam, one)
    k_cross = ((fa[..., :, None] - fa[..., None, :]) / scale) / safe_diff
    k_pp = _dk_kernel_pp(m_vals, kind)
    return jnp.where(same_q, one, jnp.where(both_p, k_pp, k_cross))


def _interior_inverse_matvec(
    m_mat: jax.Array,
    m_vals: jax.Array,
    eigvecs: jax.Array,
    f_m: jax.Array,
    php: jax.Array,
    kind: _SpectralKind,
) -> jax.Array:
    """Apply the symmetric inverse of ``D(f)(M)`` on the ``PP`` block."""
    if kind == "sqrt":
        return f_m @ php + php @ f_m
    if kind == "inv_sqrt":
        sqrt_m = _interior_sqrt(m_mat, m_vals, eigvecs)
        return -(sqrt_m @ php @ m_mat + m_mat @ php @ sqrt_m)
    return jax.jvp(_expm, (f_m,), (php,))[1]


def _shifted_inverse_matvec(
    sym_mat: jax.Array,
    raw_vals: jax.Array,
    eigvecs: jax.Array,
    eps: float,
    kind: _SpectralKind,
    scale: jax.Array,
    h: jax.Array,
) -> jax.Array:
    """Exact symmetric inverse of ``_dk_kernel_shifted``, evaluated only at AD order >= 2."""
    with jax.default_matmul_precision("float32"):
        dtype = sym_mat.dtype
        active = raw_vals > eps
        one = jnp.ones((), dtype=dtype)
        zero = jnp.zeros((), dtype=dtype)
        has_active = jnp.any(active, axis=-1, keepdims=True)
        alpha = jnp.where(has_active, jnp.max(raw_vals, axis=-1, keepdims=True), one)
        m_vals = jnp.where(active, raw_vals, alpha)
        eye = jnp.eye(sym_mat.shape[-1], dtype=dtype)
        p = _spd_active_projector(sym_mat, raw_vals, eigvecs, eps)
        q = eye - p
        m_mat = p @ sym_mat @ p + alpha[..., None] * q
        f_eps = _SCALAR_FN[kind](jnp.asarray(eps, dtype=dtype))
        f_m = _INTERIOR_OP[kind](m_mat, m_vals, eigvecs)

        php = p @ h @ p
        l_pp = p @ _interior_inverse_matvec(m_mat, m_vals, eigvecs, f_m, php, kind) @ p

        # Equilibrated PQ/QP block: D_eq^{-1} P (A H - H A) Q - Q (A H - H A) P D_eq^{-1},
        # where D_eq = P ((f(M) - f(eps) I) / scale) P + Q stays O(1) uniformly in eps.
        inv_scale = one / scale
        d_op = p @ ((f_m - f_eps * eye) * inv_scale) @ p + q
        raw_d_eig = (_SCALAR_FN[kind](m_vals) - f_eps) * inv_scale
        safe_d = active & (raw_d_eig != zero)
        inv_d_eig = jnp.where(safe_d, one / jnp.where(safe_d, raw_d_eig, one), one)

        def _inv_d_left(rhs: jax.Array) -> jax.Array:
            with jax.default_matmul_precision("float32"):
                return jax.lax.custom_linear_solve(
                    lambda x: d_op @ x,
                    rhs,
                    solve=lambda _mv, r: (
                        (eigvecs * inv_d_eig[..., None, :]) @ (jnp.swapaxes(eigvecs, -1, -2) @ r)
                    ),
                    symmetric=True,
                )

        # PQ/QP block: D^{-1} P (A H - H A) Q - Q (A H - H A) P D^{-1}, exact for general
        # (including non-symmetric) H so custom_linear_solve(symmetric=True) transposes exactly.
        comm = sym_mat @ h - h @ sym_mat
        pq_term = _inv_d_left(p @ comm @ q)
        qp_term = -jnp.swapaxes(_inv_d_left(p @ jnp.swapaxes(comm, -1, -2) @ q), -1, -2)
        l_cross = pq_term + qp_term
        return l_pp + l_cross + q @ h @ q


@functools.partial(jax.custom_jvp, nondiff_argnums=(3, 4))
def _floored_spectral(
    sym_mat: jax.Array,
    raw_vals: jax.Array,
    eigvecs: jax.Array,
    eps: float,
    kind: _SpectralKind,
) -> jax.Array:
    """One-matmul primal ``U diag(f(max(lambda, eps))) U^T`` with 4-matmul first-order AD."""
    with jax.default_matmul_precision("float32"):
        eps_arr = jnp.asarray(eps, dtype=sym_mat.dtype)
        scaled_vals = _SCALAR_FN[kind](jnp.maximum(raw_vals, eps_arr))
        return (eigvecs * scaled_vals[..., None, :]) @ jnp.swapaxes(eigvecs, -1, -2)


def _floored_spectral_jvp(
    eps: float,
    kind: _SpectralKind,
    primals: tuple[jax.Array, jax.Array, jax.Array],
    tangents: tuple[jax.Array, jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """4-matmul Daleckii-Krein first-order AD with exact arbitrary-order implicit matvec."""
    with jax.default_matmul_precision("float32"):
        sym_mat, raw_vals, eigvecs = primals
        ds, _, _ = tangents
        ds_sym = _symmetrize(ds)
        out = _floored_spectral(sym_mat, raw_vals, eigvecs, eps, kind)
        # Re-normalize syevd eigenvector columns (O(d^2), zero matmuls) so P = U_+ U_+^T has
        # unit diagonal norms and P (I - P) does not leak ~10 u column-norm drift into dP / d^2P.
        dtype = sym_mat.dtype
        one = jnp.ones((), dtype=dtype)
        two = jnp.asarray(2.0, dtype=dtype)
        col_norms = jnp.sqrt(jnp.sum(eigvecs * eigvecs, axis=-2, keepdims=True))
        unit_eigvecs = eigvecs / col_norms
        f_eps = _SCALAR_FN[kind](jnp.asarray(eps, dtype=dtype))
        scale = jnp.maximum(jnp.abs(f_eps), one)
        k_shifted = _dk_kernel_shifted(raw_vals, eps, kind, scale)

        y = jax.lax.custom_linear_solve(
            lambda h: _shifted_inverse_matvec(sym_mat, raw_vals, unit_eigvecs, eps, kind, scale, h),
            ds_sym,
            solve=lambda _mv, r: _spectral_apply(unit_eigvecs, k_shifted, r),
            symmetric=True,
        )
        all_active = jnp.all(raw_vals > eps)

        def _project_and_rescale(args: tuple[jax.Array, jax.Array]) -> jax.Array:
            """Remove the ``QQ`` block and undo ``PQ``/``QP`` equilibration in 3 matmuls."""
            with jax.default_matmul_precision("float32"):
                s, y_mat = args
                p = _spd_active_projector(s, raw_vals, unit_eigvecs, eps)
                # Since Q y Q == Q ds_sym Q identically on all orders, recovering
                # P y P + s (P y Q + Q y P) = s (P y + (P y)^T) - (2 s - 1) P y P
                # removes QQ and undoes the PQ/QP equilibration in 3 matmuls total.
                py = p @ y_mat
                pyp = py @ p
                return scale * (py + jnp.swapaxes(py, -1, -2)) - (two * scale - one) * pyp

        dout = jax.lax.cond(
            all_active,
            lambda args: args[1],
            _project_and_rescale,
            (sym_mat, y),
        )
        return out, dout


_floored_spectral.defjvp(_floored_spectral_jvp)


def _apply_spd_spectral(matrix: ArrayLike, eps: float, kind: _SpectralKind, name: str) -> jax.Array:
    """Validate, cast, run one ``stop_gradient`` ``eigh``, and apply ``_floored_spectral``."""
    with jax.default_matmul_precision("float32"):
        arr = jnp.asarray(matrix)
        _validate_square_matrix(arr, name)
        dtype = working_float_dtype(arr)
        mat = arr if arr.dtype == dtype else arr.astype(dtype)
        sym_mat = _symmetrize(mat)
        raw_vals, eigvecs = jnp.linalg.eigh(jax.lax.stop_gradient(sym_mat))
        return _floored_spectral(sym_mat, raw_vals, eigvecs, float(eps), kind)


def matrix_sqrtm(matrix: ArrayLike, *, eps: float = _DEFAULT_EPS) -> jax.Array:  # noqa: DOC502
    """Square root of a symmetric positive semi-definite matrix by eigendecomposition.

    Eigenvalues are clamped with an absolute floor ``max(lambda, eps)`` before the square root,
    keeping the result real and finite for covariance matrices that are only semi-definite in
    floating point while supporting exact arbitrary-order differentiation away from the
    ``lambda == eps`` kink (including repeated active, repeated floored, and mixed
    active/floored modes). All matrix multiplications run at ``float32`` highest precision
    (no TF32/bfloat16 truncation).

    Args:
        matrix: Symmetric positive semi-definite matrix with shape ``(..., d, d)``.
        eps: Absolute eigenvalue floor applied before ``sqrt``.

    Returns:
        The matrix square root with shape ``(..., d, d)``.

    Raises:
        ValueError: If ``matrix`` has fewer than 2 dimensions or non-square trailing axes.
    """
    return _apply_spd_spectral(matrix, eps, "sqrt", "matrix_sqrtm")


def matrix_inv_sqrtm(matrix: ArrayLike, *, eps: float = _DEFAULT_EPS) -> jax.Array:  # noqa: DOC502
    """Inverse square root ``A^{-1/2}`` of a symmetric positive-definite matrix.

    Eigenvalues are clamped with an absolute floor ``max(lambda, eps)``; exact arbitrary-order
    forward- and reverse-mode derivatives hold away from the ``lambda == eps`` kink across
    repeated active, repeated floored, and mixed active/floored modes. All matrix
    multiplications run at ``float32`` highest precision (no TF32/bfloat16 truncation).

    Args:
        matrix: Symmetric positive-definite matrix with shape ``(..., d, d)``.
        eps: Absolute eigenvalue floor applied before ``lambda**(-1/2)``.

    Returns:
        The inverse matrix square root with shape ``(..., d, d)``.

    Raises:
        ValueError: If ``matrix`` has fewer than 2 dimensions or non-square trailing axes.
    """
    return _apply_spd_spectral(matrix, eps, "inv_sqrt", "matrix_inv_sqrtm")


def matrix_log_spd(matrix: ArrayLike, *, eps: float = _DEFAULT_EPS) -> jax.Array:  # noqa: DOC502
    """Matrix logarithm ``log(A)`` of a symmetric positive-definite matrix.

    Eigenvalues are clamped with an absolute floor ``max(lambda, eps)`` via the differentiable
    Riesz spectral projector and inverted through a three-region Daleckii-Krein kernel (Taylor
    series for ``|t| < 1e-3``, ``arctanh(t)/t`` for ``1e-3 <= |t| < 0.5``, and direct
    ``(log l_i - log l_j) / (l_i - l_j)`` for wide ratios ``|t| >= 0.5``), yielding exact
    arbitrary-order derivatives away from the ``lambda == eps`` kink. All matrix multiplications
    run at ``float32`` highest precision (no TF32/bfloat16 truncation).

    Args:
        matrix: Symmetric positive-definite matrix with shape ``(..., d, d)``.
        eps: Absolute eigenvalue floor applied before ``log``.

    Returns:
        The symmetric matrix logarithm with shape ``(..., d, d)``.

    Raises:
        ValueError: If ``matrix`` has fewer than 2 dimensions or non-square trailing axes.
    """
    return _apply_spd_spectral(matrix, eps, "log", "matrix_log_spd")


__all__ = [
    "matrix_inv_sqrtm",
    "matrix_log_spd",
    "matrix_sqrtm",
]
