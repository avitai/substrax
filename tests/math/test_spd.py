"""Tests for shared differentiable SPD matrix functions in ``substrax.math``."""

from __future__ import annotations

import decimal
import re
from collections.abc import Callable
from decimal import Decimal
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from substrax.math import matrix_inv_sqrtm, matrix_log_spd, matrix_sqrtm
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number


def _rot_matrix(dim: int = 3, *, seed: int = 7) -> jax.Array:
    """Deterministic orthogonal matrix for constructing non-diagonal SPD test matrices."""
    rng = np.random.default_rng(seed)
    q_mat, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    return jnp.asarray(q_mat, dtype=jnp.float64)


def _spd_from_eigs(eigs: tuple[float, ...], *, seed: int = 7) -> jax.Array:
    """Build a symmetric matrix ``Q diag(eigs) Q^T`` in float64."""
    q_mat = _rot_matrix(len(eigs), seed=seed)
    lam = jnp.asarray(eigs, dtype=jnp.float64)
    mat = (q_mat * lam[None, :]) @ q_mat.T
    return 0.5 * (mat + mat.T)


def _sym_perturbation(dim: int, *, seed: int) -> np.ndarray:
    """Deterministic symmetric non-commuting perturbation matrix in float64."""
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((dim, dim))
    sym = 0.5 * (raw + raw.T)
    return sym / np.linalg.norm(sym)


def _dec_scalar(x: Decimal, kind: str) -> tuple[Decimal, Decimal, Decimal]:
    """Return ``(f(x), f'(x), f''(x))`` in high-precision ``Decimal`` for ``x > 0``."""
    one = Decimal(1)
    two = Decimal(2)
    if kind == "sqrt":
        s = x.sqrt()
        return s, one / (two * s), -one / (Decimal(4) * x * s)
    if kind == "inv_sqrt":
        s = x.sqrt()
        return one / s, -one / (two * x * s), Decimal(3) / (Decimal(4) * x * x * s)
    return x.ln(), one / x, -one / (x * x)


def _second_divided_difference_dec(
    li: Decimal,
    lk: Decimal,
    lj: Decimal,
    eps: Decimal,
    kind: str,
) -> Decimal:
    """Exact second divided difference ``g[l_i, l_k, l_j]`` of ``g(x) = f(max(x, eps))``."""
    zero = Decimal(0)

    def g0(x: Decimal) -> Decimal:
        return _dec_scalar(x if x > eps else eps, kind)[0]

    def g1(x: Decimal) -> Decimal:
        return zero if x <= eps else _dec_scalar(x, kind)[1]

    def g2(x: Decimal) -> Decimal:
        return zero if x <= eps else _dec_scalar(x, kind)[2]

    def d1(a: Decimal, b: Decimal) -> Decimal:
        return g1(a) if a == b else (g0(a) - g0(b)) / (a - b)

    a, b, c = sorted((li, lk, lj))
    if a == c:
        return g2(a) / Decimal(2)
    if a == b:
        return (d1(a, c) - g1(a)) / (c - a)
    if b == c:
        return (g1(c) - d1(a, c)) / (c - a)
    return (d1(b, c) - d1(a, b)) / (c - a)


def _dec_matmul(a: list[list[Decimal]], b: list[list[Decimal]]) -> list[list[Decimal]]:
    """Multiply two square ``Decimal`` matrices at the active context precision."""
    dim = len(a)
    return [
        [sum((a[i][k] * b[k][j] for k in range(dim)), Decimal(0)) for j in range(dim)]
        for i in range(dim)
    ]


def _closed_form_first_order(
    q_np: np.ndarray,
    eigs: tuple[float, ...],
    pert_np: np.ndarray,
    eps: float,
    kind: str,
) -> np.ndarray:
    """Closed-form first directional derivative ``D g(A)[E]`` at 60-digit precision."""
    dim = len(eigs)
    zero = Decimal(0)
    with decimal.localcontext(prec=60):
        q_dec = [[Decimal(float(q_np[i, j])) for j in range(dim)] for i in range(dim)]
        qt_dec = [[q_dec[j][i] for j in range(dim)] for i in range(dim)]
        p_dec = [[Decimal(float(pert_np[i, j])) for j in range(dim)] for i in range(dim)]
        eigs_dec = [Decimal(float(v)) for v in eigs]
        eps_dec = Decimal(float(eps))

        def g0(x: Decimal) -> Decimal:
            return _dec_scalar(x if x > eps_dec else eps_dec, kind)[0]

        def g1(x: Decimal) -> Decimal:
            return zero if x <= eps_dec else _dec_scalar(x, kind)[1]

        e_tilde = _dec_matmul(_dec_matmul(qt_dec, p_dec), q_dec)
        mid = [[zero] * dim for _ in range(dim)]
        for i in range(dim):
            for j in range(dim):
                li, lj = eigs_dec[i], eigs_dec[j]
                dd = g1(li) if li == lj else (g0(li) - g0(lj)) / (li - lj)
                mid[i][j] = dd * e_tilde[i][j]
        out_dec = _dec_matmul(_dec_matmul(q_dec, mid), qt_dec)
        return np.array([[float(out_dec[i][j]) for j in range(dim)] for i in range(dim)])


def _closed_form_second_order(
    q_np: np.ndarray,
    eigs: tuple[float, ...],
    pert_np: np.ndarray,
    eps: float,
    kind: str,
) -> np.ndarray:
    """Closed-form second directional derivative ``D^2 g(A)[E, E]`` at 60-digit precision."""
    dim = len(eigs)
    with decimal.localcontext(prec=60):
        q_dec = [[Decimal(float(q_np[i, j])) for j in range(dim)] for i in range(dim)]
        qt_dec = [[q_dec[j][i] for j in range(dim)] for i in range(dim)]
        p_dec = [[Decimal(float(pert_np[i, j])) for j in range(dim)] for i in range(dim)]
        eigs_dec = [Decimal(float(v)) for v in eigs]
        eps_dec = Decimal(float(eps))
        e_tilde = _dec_matmul(_dec_matmul(qt_dec, p_dec), q_dec)
        mid = [[Decimal(0)] * dim for _ in range(dim)]
        for i in range(dim):
            for j in range(dim):
                acc = Decimal(0)
                for k in range(dim):
                    acc += (
                        _second_divided_difference_dec(
                            eigs_dec[i], eigs_dec[k], eigs_dec[j], eps_dec, kind
                        )
                        * e_tilde[i][k]
                        * e_tilde[k][j]
                    )
                mid[i][j] = Decimal(2) * acc
        out_dec = _dec_matmul(_dec_matmul(q_dec, mid), qt_dec)
        return np.array([[float(out_dec[i][j]) for j in range(dim)] for i in range(dim)])


@pytest.mark.parametrize(
    ("name", "op"),
    [
        ("sqrtm", matrix_sqrtm),
        ("inv_sqrtm", matrix_inv_sqrtm),
        ("log_spd", matrix_log_spd),
    ],
)
def test_spd_float32_lowering_uses_highest_precision_matmuls(
    name: str,
    op: Callable[..., jax.Array],
) -> None:
    """Every float32 ``dot_general`` in value and ``jax.grad`` lowers to ``[HIGHEST, HIGHEST]``."""
    x = jnp.eye(4, dtype=jnp.float32) * jnp.float32(2.0)
    primal_txt = jax.jit(op).lower(x).as_text()
    grad_txt = jax.jit(jax.grad(lambda z: jnp.sum(op(z)))).lower(x).as_text()
    for label, txt in (("primal", primal_txt), ("grad", grad_txt)):
        dot_lines = [ln for ln in txt.splitlines() if "dot_general" in ln]
        assert len(dot_lines) > 0, f"{name} {label} lowered with no dot_general"
        for ln in dot_lines:
            precisions = re.findall(r"precision = \[(\w+), (\w+)\]", ln)
            assert precisions == [("HIGHEST", "HIGHEST")], (
                f"{name} {label} dot_general lacks HIGHEST precision: {ln}"
            )


@pytest.mark.parametrize(
    ("name", "op", "expected_coeffs"),
    [
        ("sqrtm", matrix_sqrtm, (1.0 / 4.0, -1.0 / 32.0, 3.0 / 256.0)),
        ("inv_sqrtm", matrix_inv_sqrtm, (-1.0 / 16.0, 3.0 / 128.0, -15.0 / 1024.0)),
        ("log_spd", matrix_log_spd, (1.0 / 4.0, -1.0 / 16.0, 1.0 / 32.0)),
    ],
)
def test_spd_third_order_taylor_jets_at_4i(
    name: str,
    op: Callable[..., jax.Array],
    expected_coeffs: tuple[float, float, float],
) -> None:
    """First, second, and third derivatives along ``4I + t V`` match exact Taylor series."""
    with jax.enable_x64(True):
        eye4 = 4.0 * jnp.eye(4, dtype=jnp.float64)
        v_np = _sym_perturbation(4, seed=23)
        v = jnp.asarray(v_np, dtype=jnp.float64)

        def path(t: jax.Array) -> jax.Array:
            return op(eye4 + t * v, eps=1e-8)

        d1_fn = jax.jacfwd(path)
        d2_fn = jax.jacfwd(d1_fn)
        d3_fn = jax.jacfwd(d2_fn)
        t0 = jnp.float64(0.0)
        v2 = v_np @ v_np
        v3 = v2 @ v_np
        c1, c2, c3 = expected_coeffs
        for order, got, ref in (
            (1, d1_fn(t0), c1 * v_np),
            (2, d2_fn(t0), c2 * v2),
            (3, d3_fn(t0), c3 * v3),
        ):
            assert_forward_error(got, ref, condition=1.0, what=f"{name} 4I order {order}")


@pytest.mark.parametrize(
    ("kind", "op"),
    [
        ("sqrt", matrix_sqrtm),
        ("inv_sqrt", matrix_inv_sqrtm),
        ("log", matrix_log_spd),
    ],
)
@pytest.mark.parametrize(
    ("eigs", "seed"),
    [
        ((0.5, 1.5, 3.0), 11),
        ((2.0, 2.0, 1.0), 13),
        ((-0.05, -0.02, 1.2, 2.5), 17),
        ((-0.05, -0.02, 0.7, 1.3, 2.2), 73),
        ((0.02, 0.02, 2.5), 19),
        ((-0.3, 0.004, 0.9, 3.1), 5),
        ((-0.1, 1e-3, 0.5, 2.0), 7),
        ((-0.2, 0.02, 0.03, 1.0), 9),
    ],
)
@pytest.mark.parametrize("eps", [0.1, 1e-8])
def test_spd_second_order_closed_form_jvp_jvp_and_jvp_grad(
    kind: str,
    op: Callable[..., jax.Array],
    eigs: tuple[float, ...],
    seed: int,
    eps: float,
) -> None:
    """First-order ``jvp`` and second-order ``jvp(jvp)`` / ``jvp(grad)`` match 60-digit refs."""
    dim = len(eigs)
    with jax.enable_x64(True):
        q_np = np.asarray(_rot_matrix(dim, seed=seed), dtype=np.float64)
        mat = _spd_from_eigs(eigs, seed=seed)
        pert_np = _sym_perturbation(dim, seed=seed + 100)
        pert = jnp.asarray(pert_np, dtype=jnp.float64)

        def sym_op(x: jax.Array) -> jax.Array:
            return op(0.5 * (x + x.T), eps=eps)

        ref1 = _closed_form_first_order(q_np, eigs, pert_np, eps, kind)
        ref = _closed_form_second_order(q_np, eigs, pert_np, eps, kind)

        @jax.jit
        def first_jvp(pair: tuple[jax.Array, jax.Array]) -> jax.Array:
            x, v = pair
            return jax.jvp(sym_op, (x,), (v,))[1]

        ad_jvp1 = first_jvp((mat, pert))
        kappa_jvp1 = mixed_condition_number(first_jvp, (mat, pert))
        assert_forward_error(
            ad_jvp1,
            ref1,
            condition=max(float(kappa_jvp1), 1.0),
            what=f"{kind} jvp eigs={eigs} eps={eps}",
        )

        @jax.jit
        def second_jvp(pair: tuple[jax.Array, jax.Array]) -> jax.Array:
            x, v = pair
            return jax.jvp(lambda y: jax.jvp(sym_op, (y,), (v,))[1], (x,), (v,))[1]

        ad_jvp2 = second_jvp((mat, pert))
        kappa_jvp2 = mixed_condition_number(second_jvp, (mat, pert))
        assert_forward_error(
            ad_jvp2,
            ref,
            condition=max(float(kappa_jvp2), 1.0),
            what=f"{kind} jvp(jvp) eigs={eigs} eps={eps}",
        )

        # Reverse-then-forward HVP with a non-symmetric weight W separate from direction E:
        # catches inverse-matvec rules that only hold on symmetric inputs.
        rng_w = np.random.default_rng(seed + 200)
        w_nonsym = jnp.asarray(rng_w.standard_normal((dim, dim)), dtype=jnp.float64)
        w_sym = 0.5 * (w_nonsym + w_nonsym.T)

        @jax.jit
        def hvp_nonsym_scalar(inputs: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
            x, v, w = inputs

            def grad_fn(y: jax.Array) -> jax.Array:
                return jax.grad(lambda z: jnp.sum(sym_op(z) * w))(y)

            return jnp.sum(v * jax.jvp(grad_fn, (x,), (v,))[1])

        ad_hvp_nonsym = hvp_nonsym_scalar((mat, pert, w_nonsym))
        ref_hvp_nonsym = jnp.sum(w_sym * jnp.asarray(ref, dtype=jnp.float64))
        kappa_hvp_nonsym = mixed_condition_number(hvp_nonsym_scalar, (mat, pert, w_nonsym))
        assert_forward_error(
            ad_hvp_nonsym,
            ref_hvp_nonsym,
            condition=max(float(kappa_hvp_nonsym), 1.0),
            what=f"{kind} jvp(grad) nonsymmetric W eigs={eigs} eps={eps}",
        )


@pytest.mark.parametrize(
    ("kind", "op"),
    [
        ("sqrt", matrix_sqrtm),
        ("inv_sqrt", matrix_inv_sqrtm),
        ("log", matrix_log_spd),
    ],
)
@pytest.mark.parametrize("eps", [0.1, 1e-8])
def test_spd_hessian_invariance_to_nonsymmetric_cotangent(
    kind: str,
    op: Callable[..., jax.Array],
    eps: float,
) -> None:
    """``jax.hessian`` of ``sum(op(sym(x)) * W)`` matches symmetrized ``0.5 * (W + W.T)``."""
    eigs = (-0.05, -0.02, 0.7, 1.3, 2.2)
    dim = len(eigs)
    with jax.enable_x64(True):
        mat = _spd_from_eigs(eigs, seed=73)
        rng = np.random.default_rng(74)
        w_nonsym = jnp.asarray(rng.standard_normal((dim, dim)), dtype=jnp.float64)
        w_sym = 0.5 * (w_nonsym + w_nonsym.T)

        def loss_nonsym(x: jax.Array) -> jax.Array:
            return jnp.sum(op(0.5 * (x + x.T), eps=eps) * w_nonsym)

        def loss_sym(x: jax.Array) -> jax.Array:
            return jnp.sum(op(0.5 * (x + x.T), eps=eps) * w_sym)

        hess_sym_fn = jax.jit(jax.hessian(loss_sym))
        hess_nonsym = jax.jit(jax.hessian(loss_nonsym))(mat)
        hess_sym = hess_sym_fn(mat)
        hess_fwd = jax.jit(jax.jacfwd(jax.jacfwd(loss_nonsym)))(mat)
        kappa_hess = max(float(mixed_condition_number(hess_sym_fn, mat)), 1.0)
        assert_forward_error(
            hess_nonsym,
            hess_sym,
            condition=kappa_hess,
            what=f"{kind} hessian nonsymmetric vs symmetrized W eps={eps}",
        )
        assert_forward_error(
            hess_nonsym,
            hess_fwd,
            condition=kappa_hess,
            what=f"{kind} hessian vs jacfwd(jacfwd) nonsymmetric W eps={eps}",
        )


@pytest.mark.parametrize(
    ("name", "op", "scalar_fn"),
    [
        ("sqrtm", matrix_sqrtm, np.sqrt),
        ("inv_sqrtm", matrix_inv_sqrtm, lambda x: 1.0 / np.sqrt(x)),
        ("log_spd", matrix_log_spd, np.log),
    ],
)
@pytest.mark.parametrize(
    ("eigs", "seed"),
    [
        ((0.5, 1.5, 3.0), 7),
        ((0.02, 1.2, 3.5), 29),
        ((0.02, 0.02, 2.5), 31),
        ((2.0, 2.0, 2.0), 37),
        ((2.0, 2.0, 1.0), 41),
    ],
)
def test_spd_operators_check_grads_away_from_kink_and_forward_accuracy(
    name: str,
    op: Callable[..., jax.Array],
    scalar_fn: Callable[[Any], np.ndarray],
    eigs: tuple[float, ...],
    seed: int,
) -> None:
    """``check_grads`` passes at orders 1 to 3 when the finite-difference step clears the kink."""
    eps = 0.1
    with jax.enable_x64(True):
        mat = _spd_from_eigs(eigs, seed=seed)
        q_np = np.asarray(_rot_matrix(len(eigs), seed=seed), dtype=np.float64)
        ref_eigs = np.maximum(np.asarray(eigs, dtype=np.float64), eps)
        ref = (q_np * scalar_fn(ref_eigs)[None, :]) @ q_np.T

        def sym_op(x: jax.Array) -> jax.Array:
            return op(0.5 * (x + x.T), eps=eps)

        out = sym_op(mat)
        kappa = mixed_condition_number(sym_op, mat)
        assert_forward_error(out, ref, condition=kappa, what=f"{name} eigs={eigs}")

        # All eigenvalues are separated from eps=0.1 by at least 0.08 >> 1e-5, so the
        # finite-difference stencil does not cross the kink at lambda == eps.
        check_grads(sym_op, (mat,), order=3, modes=("fwd", "rev"), eps=1e-5, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(
    ("name", "op", "scalar_fn"),
    [
        ("sqrtm", matrix_sqrtm, np.sqrt),
        ("inv_sqrtm", matrix_inv_sqrtm, lambda x: 1.0 / np.sqrt(x)),
        ("log_spd", matrix_log_spd, np.log),
    ],
)
@pytest.mark.parametrize(
    ("eigs", "seed"),
    [
        ((0.5, 1.5, 3.0), 43),
        ((1e-2, 1e-2, 1.0, 100.0), 47),
    ],
)
def test_spd_float32_forward_accuracy_against_float64_reference(
    name: str,
    op: Callable[..., jax.Array],
    scalar_fn: Callable[[Any], np.ndarray],
    eigs: tuple[float, ...],
    seed: int,
) -> None:
    """Float32 outputs (including wide spectra with partial degeneracy) meet LAPACK accuracy."""
    eps = 1e-8
    with jax.enable_x64(True):
        mat64 = _spd_from_eigs(eigs, seed=seed)
        q_np = np.asarray(_rot_matrix(len(eigs), seed=seed), dtype=np.float64)
        ref = (q_np * scalar_fn(np.maximum(np.asarray(eigs), eps))[None, :]) @ q_np.T
        kappa = mixed_condition_number(lambda x: op(0.5 * (x + x.T), eps=eps), mat64)

    mat32 = jnp.asarray(np.asarray(mat64, dtype=np.float32), dtype=jnp.float32)
    out32 = jax.jit(lambda x: op(x, eps=eps))(mat32)
    assert out32.dtype == jnp.float32
    assert_forward_error(out32, ref, condition=kappa, what=f"{name} f32 eigs={eigs}")


def test_spd_log_three_loewner_regions_transforms_and_single_eigh_cheap_primal() -> None:
    """Cover all three Loewner regions for ``log``, batching, strict flags, and single ``eigh``."""
    with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
        # Small gap (|t| < 1e-3), mid gap (1e-3 <= |t| < 0.5), wide gap (|t| >= 0.5).
        mat_regions = _spd_from_eigs((1.0, 1.0 + 1e-4, 1.5, 20.0), seed=53)
        q_np = np.asarray(_rot_matrix(4, seed=53), dtype=np.float64)
        ref_log = (q_np * np.log(np.array([1.0, 1.0 + 1e-4, 1.5, 20.0]))[None, :]) @ q_np.T
        got_log = jax.jit(matrix_log_spd)(mat_regions)
        kappa = mixed_condition_number(lambda x: matrix_log_spd(0.5 * (x + x.T)), mat_regions)
        assert_forward_error(got_log, ref_log, condition=kappa, what="matrix_log_spd 3-region")

        # Batched vmap vs direct batched call parity and strict debug_infs.
        with jax.debug_infs(True):
            batch = jnp.stack(
                [
                    _spd_from_eigs((0.5, 1.5, 3.0), seed=59),
                    _spd_from_eigs((0.02, 1.2, 2.5), seed=61),
                ]
            )
            for op in (matrix_sqrtm, matrix_inv_sqrtm, matrix_log_spd):
                direct = jax.jit(lambda x, f=op: f(x, eps=0.1))(batch)
                mapped = jax.jit(jax.vmap(lambda x, f=op: f(x, eps=0.1)))(batch)
                for idx in range(batch.shape[0]):
                    cond = mixed_condition_number(
                        lambda x, f=op: f(0.5 * (x + x.T), eps=0.1), batch[idx]
                    )
                    assert_forward_error(
                        direct[idx],
                        np.asarray(mapped[idx]),
                        condition=max(float(cond), 1.0),
                        what=f"{op.__name__} batch vs vmap row {idx}",
                    )

                # Single syevd eigendecomposition in primal and gradient compiled HLO.
                sample = batch[0]
                primal_hlo = (
                    jax.jit(lambda x, f=op: f(x, eps=0.1)).lower(sample).compile().as_text() or ""
                )
                grad_hlo = (
                    jax.jit(jax.grad(lambda x, f=op: jnp.sum(f(x, eps=0.1))))
                    .lower(sample)
                    .compile()
                    .as_text()
                    or ""
                )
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


@pytest.mark.parametrize(
    ("name", "op"),
    [
        ("sqrtm", matrix_sqrtm),
        ("inv_sqrtm", matrix_inv_sqrtm),
        ("log_spd", matrix_log_spd),
    ],
)
def test_spd_first_order_grad_matches_daleckii_krein_matmul_budget(
    name: str,
    op: Callable[..., jax.Array],
) -> None:
    """First-order ``jax.grad`` stays within the Daleckii-Krein matmul flop budget (#174)."""
    dim = 64
    x = jnp.eye(dim, dtype=jnp.float32) * jnp.float32(2.0)
    compiled = jax.jit(jax.grad(lambda z: jnp.sum(op(z)))).lower(x).compile()
    ca = compiled.cost_analysis()
    entry = ca if isinstance(ca, dict) else (ca[0] if ca else {})
    flops = float(entry["flops"])
    # 4 Daleckii-Krein matmuls (8 d^3) plus O(d^2) elementwise overhead (strictly <= 10 d^3).
    assert flops <= 10.0 * (dim**3), (
        f"{name} grad compiled to {flops:.3e} flops ({flops / dim**3:.2f} d^3 > 10 d^3)"
    )


@pytest.mark.parametrize(
    ("name", "op"),
    [
        ("sqrtm", matrix_sqrtm),
        ("inv_sqrtm", matrix_inv_sqrtm),
        ("log_spd", matrix_log_spd),
    ],
)
def test_spd_vmap_mixed_active_floored_higher_order_strict(
    name: str,
    op: Callable[..., jax.Array],
) -> None:
    """``vmap`` higher-order AD and ``jacrev(jacrev)`` pass on mixed active/floored batches."""
    eps = 1e-8
    with (
        jax.enable_x64(True),
        jax.debug_nans(True),
        jax.debug_infs(True),
        jax.numpy_dtype_promotion("strict"),
    ):
        a_spd = _spd_from_eigs((0.2, 0.5, 1.2, 3.0), seed=5)
        a_flr = _spd_from_eigs((-0.2, 0.02, 0.03, 1.0), seed=9)
        batch = jnp.stack([a_spd, a_flr])
        pert = jnp.asarray(_sym_perturbation(4, seed=109), dtype=jnp.float64)
        rng_w = np.random.default_rng(209)
        w_mat = jnp.asarray(rng_w.standard_normal((4, 4)), dtype=jnp.float64)

        def loss(x: jax.Array) -> jax.Array:
            return jnp.sum(op(0.5 * (x + jnp.swapaxes(x, -1, -2)), eps=eps) * w_mat)

        vg = jax.jit(jax.vmap(jax.grad(loss)))(batch)
        vj = jax.jit(jax.vmap(lambda x: jax.jvp(jax.grad(loss), (x,), (pert,))[1]))(batch)
        vh = jax.jit(jax.vmap(jax.hessian(loss)))(batch)
        jr = jax.jit(jax.jacrev(jax.jacrev(loss)))(a_flr)

        assert vg.shape == (2, 4, 4)
        assert vj.shape == (2, 4, 4)
        assert vh.shape == (2, 4, 4, 4, 4)
        assert jr.shape == (4, 4, 4, 4)
        assert bool(jnp.all(jnp.isfinite(vg)))
        assert bool(jnp.all(jnp.isfinite(vj)))
        assert bool(jnp.all(jnp.isfinite(vh)))
        assert bool(jnp.all(jnp.isfinite(jr)))
        # Vmapped Hessian on each slice matches single-item jacrev(jacrev).
        kappa_h = max(float(mixed_condition_number(jax.jit(jax.hessian(loss)), a_flr)), 1.0)
        assert_forward_error(
            vh[1],
            jr,
            condition=kappa_h,
            what=f"{name} vmap(hessian) vs jacrev(jacrev) floored slice",
        )
