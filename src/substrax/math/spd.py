"""Differentiable symmetric positive-definite (SPD) matrix functions with degenerate-safe AD.

All three spectral operators (``matrix_sqrtm``, ``matrix_inv_sqrtm``, ``matrix_log_spd``)
evaluate ``U diag(f(max(lambda, eps))) U^T`` in one matrix multiply on the value path from a
single ``stop_gradient`` eigendecomposition, and separate first-order and higher-order AD
through a self-adjoint Daleckii-Krein linear primitive sharing that same eigendecomposition:

1. **First-order forward and reverse AD (4 matmuls on both strictly SPD and floored inputs):**
   the primitive ``_spd_dk_apply_p`` evaluates the unscaled Daleckii-Krein operator
   ``U (K * (U^T rhs U)) U^T`` (Daleckii & Krein 1956; Higham 2008, *Functions of Matrices*,
   Theorem 3.11) where ``K`` equals the cancellation-free divided-difference kernel on the
   active block ``PP``, ``(f(l_i) - f(eps)) / (l_i - l_j)`` on the cross blocks
   ``PQ``/``QP``, and ``0`` on the floored block ``QQ``. Defining the linear Fréchet operator
   as a JAX primitive with its own JVP, self-adjoint transpose, and batching rules follows
   JAX's custom-primitive pattern (precedent: ``lineax`` ``linear_solve_p`` in
   ``lineax/_solve.py``), so ``jax.grad`` and ``jax.jvp`` run in 4 matmuls (``8 d^3``) with
   no projector matmuls and no rescaling.
2. **Higher-order forward and reverse-then-forward AD:** differentiating ``_spd_dk_apply_p``
   with respect to the matrix (invoked only at AD order >= 2, such as ``jvp(jvp)``,
   ``jvp(grad)``, ``jax.hessian``, and third-order derivatives) delegates via ``jax.lax.cond``
   to the smooth interior operator ``f(M)`` when all eigenvalues exceed ``eps``, and to the
   Riesz spectral projector decomposition ``P f(M) P + f(eps) (I - P)`` with
   ``M = P A P + alpha (I - P)`` (Kato 1995, *Perturbation Theory for Linear Operators*,
   Ch. II, §1.4; Higham 2008, Ch. 1 and Ch. 3; JAX ``_pinv_jvp`` projector pattern in
   ``jax/_src/numpy/linalg.py``) when any eigenvalue is floored. The projector derivative
   ``dP`` solves the smooth block-commutator equation via ``jax.lax.custom_linear_solve``,
   which supports arbitrary-order differentiation without forming ``(f(M) - f(eps) I)^{-1}``,
   so second- and higher-order derivatives remain backward-stable uniformly in ``eps``
   (including ``inv_sqrt`` at ``eps=1e-8``), away from the ``lambda == eps`` kink, while
   executing under ``jax.numpy_dtype_promotion("strict")``, ``jax.debug_nans(True)``, and
   ``jax.debug_infs(True)`` with at most one ``syevd`` call.

Cost note under ``jax.vmap``:
    For unbatched calls, ``jax.lax.cond`` executes only the active or floored higher-order
    branch. Under ``jax.vmap``, XLA lowers ``jax.lax.cond`` to a ``select``, so batched
    higher-order calls (such as ``vmap(jvp(grad))``) execute both ``_active_d2`` and
    ``_floored_d2`` across the batch; measured CPU wall-time overhead at ``d=256``,
    ``batch=8`` is approximately 1.12x for ``matrix_sqrtm``, 1.19x for ``matrix_inv_sqrtm``,
    and 1.67x for ``matrix_log_spd`` relative to evaluating ``_direct_pfmp`` alone.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any, Literal

import jax
import jax.core
import jax.extend.core
import jax.numpy as jnp
from jax.interpreters import ad, batching, mlir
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


def _dk_kernel_exact(raw_vals: jax.Array, eps: float, kind: _SpectralKind) -> jax.Array:
    """Unscaled Daleckii-Krein kernel (``K_pp`` on ``PP``, exact on ``PQ``, ``0`` on ``QQ``)."""
    dtype = raw_vals.dtype
    zero = jnp.zeros((), dtype=dtype)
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
    k_cross = (fa[..., :, None] - fa[..., None, :]) / safe_diff
    k_pp = _dk_kernel_pp(m_vals, kind)
    return jnp.where(same_q, zero, jnp.where(both_p, k_pp, k_cross))


def _direct_pfmp(
    sym_mat: jax.Array,
    raw_vals: jax.Array,
    unit_eigvecs: jax.Array,
    eps: float,
    kind: _SpectralKind,
) -> jax.Array:
    """Structured Riesz-projector representation ``P f(M) P + f(eps) (I - P)`` for AD order >= 2."""
    with jax.default_matmul_precision("float32"):
        dtype = sym_mat.dtype
        eps_arr = jnp.asarray(eps, dtype=dtype)
        active = raw_vals > eps_arr
        one = jnp.ones((), dtype=dtype)
        has_active = jnp.any(active, axis=-1, keepdims=True)
        alpha = jnp.where(has_active, jnp.max(raw_vals, axis=-1, keepdims=True), one)
        m_vals = jnp.where(active, raw_vals, alpha)
        eye = jnp.eye(sym_mat.shape[-1], dtype=dtype)
        p = _spd_active_projector(sym_mat, raw_vals, unit_eigvecs, eps)
        q = eye - p
        m_mat = p @ sym_mat @ p + alpha[..., None] * q
        f_m = _INTERIOR_OP[kind](m_mat, m_vals, unit_eigvecs)
        f_eps = _SCALAR_FN[kind](eps_arr)
        return p @ f_m @ p + f_eps * q


_spd_dk_apply_p = jax.extend.core.Primitive("spd_dk_apply")


def _dk_apply_impl(
    sym_mat: jax.Array,
    raw_vals: jax.Array,
    eigvecs: jax.Array,
    ds_sym: jax.Array,
    *,
    eps: float,
    kind: _SpectralKind,
) -> jax.Array:
    """Evaluate the 4-matmul unscaled Daleckii-Krein linear operator ``U (K * (U^T dS U)) U^T``."""
    del sym_mat
    with jax.default_matmul_precision("float32"):
        kernel = _dk_kernel_exact(raw_vals, eps, kind)
        return _spectral_apply(eigvecs, kernel, ds_sym)


def _dk_apply_abstract_eval(
    sym_mat: jax.core.AbstractValue,
    raw_vals: jax.core.AbstractValue,
    eigvecs: jax.core.AbstractValue,
    ds_sym: jax.core.ShapedArray,
    *,
    eps: float,
    kind: _SpectralKind,
) -> jax.core.ShapedArray:
    """Return the output shaped array matching ``ds_sym``."""
    del sym_mat, raw_vals, eigvecs, eps, kind
    return jax.core.ShapedArray(ds_sym.shape, ds_sym.dtype)


def _dk_apply_jvp(
    primals: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    tangents: tuple[Any, Any, Any, Any],
    *,
    eps: float,
    kind: _SpectralKind,
) -> tuple[jax.Array, Any]:
    """Differentiate the Daleckii-Krein operator using ``_interior_op`` or ``_direct_pfmp``."""
    sym_mat, raw_vals, eigvecs, ds_sym = primals
    d_sym, _, _, d_ds = tangents
    out = _spd_dk_apply_p.bind(sym_mat, raw_vals, eigvecs, ds_sym, eps=eps, kind=kind)
    tangent_out: Any = None
    if type(d_ds) is not ad.Zero:
        tangent_out = _spd_dk_apply_p.bind(
            sym_mat, raw_vals, eigvecs, _symmetrize(d_ds), eps=eps, kind=kind
        )
    if type(d_sym) is not ad.Zero:
        with jax.default_matmul_precision("float32"):
            d_sym_sym = _symmetrize(d_sym)
            # Re-normalize syevd columns (O(d^2), zero matmuls) so P = U_+ U_+^T has unit
            # diagonal norms and P (I - P) does not leak ~10 u drift into dP / d^2P.
            col_norms = jnp.sqrt(jnp.sum(eigvecs * eigvecs, axis=-2, keepdims=True))
            unit_eigvecs = eigvecs / col_norms
            eps_arr = jnp.asarray(eps, dtype=raw_vals.dtype)
            all_active = jnp.all(raw_vals > eps_arr)
            # Clamp raw_vals for the speculative _active_d2 branch when vmap lowers cond to select.
            safe_vals = jnp.maximum(raw_vals, eps_arr)

            def _active_d2(args: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
                s, d, e = args
                return jax.jvp(
                    lambda m: jax.jvp(
                        lambda x: _INTERIOR_OP[kind](x, safe_vals, unit_eigvecs), (m,), (e,)
                    )[1],
                    (s,),
                    (d,),
                )[1]

            def _floored_d2(args: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
                s, d, e = args
                return jax.jvp(
                    lambda m: jax.jvp(
                        lambda x: _direct_pfmp(x, raw_vals, unit_eigvecs, eps, kind), (m,), (e,)
                    )[1],
                    (s,),
                    (d,),
                )[1]

            d2 = jax.lax.cond(all_active, _active_d2, _floored_d2, (sym_mat, d_sym_sym, ds_sym))
        tangent_out = d2 if tangent_out is None else tangent_out + d2
    if tangent_out is None:
        tangent_out = ad.Zero(jax.core.ShapedArray(out.shape, out.dtype))
    return out, tangent_out


def _dk_apply_transpose(
    cts: jax.Array | ad.Zero,
    sym_mat: jax.Array,
    raw_vals: jax.Array,
    eigvecs: jax.Array,
    ds_sym: jax.Array | ad.UndefinedPrimal,
    *,
    eps: float,
    kind: _SpectralKind,
) -> tuple[None, None, None, jax.Array | ad.Zero]:
    """Self-adjoint transpose of the Daleckii-Krein operator with respect to ``ds_sym``."""
    if isinstance(cts, ad.Zero):
        aval = (
            ds_sym.aval
            if isinstance(ds_sym, ad.UndefinedPrimal)
            else jax.core.ShapedArray(ds_sym.shape, ds_sym.dtype)
        )
        return (None, None, None, ad.Zero(aval))
    return (
        None,
        None,
        None,
        _spd_dk_apply_p.bind(sym_mat, raw_vals, eigvecs, _symmetrize(cts), eps=eps, kind=kind),
    )


def _dk_apply_batch(
    batched_args: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    batch_dims: tuple[int | None, int | None, int | None, int | None],
    *,
    eps: float,
    kind: _SpectralKind,
) -> tuple[jax.Array, int]:
    """Batching rule aligning all inputs along leading axis 0."""
    bsize = next(x.shape[b] for x, b in zip(batched_args, batch_dims, strict=True) if b is not None)
    aligned = [
        batching.bdim_at_front(x, b, bsize) for x, b in zip(batched_args, batch_dims, strict=True)
    ]
    return _spd_dk_apply_p.bind(*aligned, eps=eps, kind=kind), 0


_spd_dk_apply_p.def_impl(_dk_apply_impl)
_spd_dk_apply_p.def_abstract_eval(_dk_apply_abstract_eval)
ad.primitive_jvps[_spd_dk_apply_p] = _dk_apply_jvp
ad.primitive_transposes[_spd_dk_apply_p] = _dk_apply_transpose
batching.primitive_batchers[_spd_dk_apply_p] = _dk_apply_batch
mlir.register_lowering(_spd_dk_apply_p, mlir.lower_fun(_dk_apply_impl, multiple_results=False))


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
    """4-matmul Daleckii-Krein first-order AD with exact Riesz-projector higher-order AD."""
    sym_mat, raw_vals, eigvecs = primals
    ds, _, _ = tangents
    ds_sym = _symmetrize(ds)
    out = _floored_spectral(sym_mat, raw_vals, eigvecs, eps, kind)
    dout = _spd_dk_apply_p.bind(sym_mat, raw_vals, eigvecs, ds_sym, eps=eps, kind=kind)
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
