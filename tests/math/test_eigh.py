"""Tests for ``substrax.math.eigh`` zero-matrix guard and solver dispatch."""

from __future__ import annotations

import gc

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from substrax.math import eigh, matrix_log_spd, matrix_sqrtm, singular_values
from substrax.math.eigh import _eigh_with_solver  # pyright: ignore[reportPrivateUsage]
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number


def _make_poison_solver(*, lower: bool = True):
    """Build a stand-in ``eigh`` solver reproducing both GPU cuSOLVER quirks on CPU.

    - Returns ``NaN`` whenever the triangle the solver reads (lower or upper) is all zero
      (cuSOLVER 11.7.5.82 ``syevd`` uninitialized workspace read, cupy#6539).
    - Returns eigenvalues ``1 - 2**-24`` for the identity matrix (GPU Jacobi solver up to
      size 32, where subtracting exact ``1`` would leave ``-5.96e-8``).
    """

    def _solver(mat: jax.Array) -> tuple[jax.Array, jax.Array]:
        eigvals, eigvecs = jnp.linalg.eigh(mat, UPLO="L" if lower else "U", symmetrize_input=False)
        zero_val = jnp.zeros((), dtype=mat.dtype)
        tri = jnp.tril(mat) if lower else jnp.triu(mat)
        is_zero = jnp.all(tri == zero_val, axis=(-2, -1), keepdims=True)
        # Produce NaN via 0/0 only on zero-triangle slices so debug_nans passes when shifted.
        denom = jnp.where(
            is_zero, jnp.zeros((), dtype=eigvals.dtype), jnp.ones((), dtype=eigvals.dtype)
        )
        poison = jnp.zeros((), dtype=eigvals.dtype) / denom
        eye = jnp.eye(mat.shape[-1], dtype=mat.dtype)
        eye_tri = jnp.tril(eye) if lower else jnp.triu(eye)
        is_eye = jnp.all(tri == eye_tri, axis=(-2, -1))
        # Mimic GPU Jacobi returning 1 - 2**-24 on the identity in float32/complex64.
        jacobi_bias = jnp.asarray(2.0**-24, dtype=eigvals.dtype)
        eigvals = jnp.where(is_eye[..., None], eigvals - jacobi_bias, eigvals)
        return eigvals + poison[..., 0], eigvecs + poison.astype(eigvecs.dtype)

    return _solver


_poison_zero_solver = _make_poison_solver(lower=True)


def _draw_symmetric_f32_and_f64(
    shape: tuple[int, ...], *, seed: int
) -> tuple[jax.Array, jax.Array]:
    """Draw a real symmetric ``float32`` matrix (or batch) and its exact ``float64`` twin."""
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal(shape).astype(np.float32)
    sym32 = np.float32(0.5) * (raw + np.swapaxes(raw, -1, -2))
    return jnp.asarray(sym32, dtype=jnp.float32), jnp.asarray(sym32, dtype=jnp.float64)


def _draw_hermitian_c64_and_c128(
    shape: tuple[int, ...], *, seed: int
) -> tuple[jax.Array, jax.Array]:
    """Draw a complex Hermitian ``complex64`` matrix (or batch) and its ``complex128`` twin."""
    rng = np.random.default_rng(seed)
    re = rng.standard_normal(shape).astype(np.float32)
    im = rng.standard_normal(shape).astype(np.float32)
    raw = re + 1j * im
    herm64 = np.complex64(0.5) * (raw + np.swapaxes(raw, -1, -2).conj())
    return jnp.asarray(herm64, dtype=jnp.complex64), jnp.asarray(herm64, dtype=jnp.complex128)


def _make_hermitian(re: jax.Array, im: jax.Array) -> jax.Array:
    """Build a Hermitian matrix from real and imaginary parameter arrays."""
    raw = jax.lax.complex(re, im)
    half = jnp.asarray(0.5, dtype=raw.dtype)
    return half * (raw + jnp.swapaxes(raw, -1, -2).conj())


def test_stand_in_solver_positive_control_returns_nan_on_zero_matrix() -> None:
    """Positive control: unguarded solver gives NaN on zero triangles and drifts on I."""
    zeros = jnp.zeros((4, 4), dtype=jnp.float32)
    vals, vecs = _poison_zero_solver(zeros)
    assert bool(jnp.all(jnp.isnan(vals)))
    assert bool(jnp.all(jnp.isnan(vecs)))

    upper_only = jnp.triu(jnp.ones((4, 4), dtype=jnp.float32), k=1)
    assert bool(jnp.all(jnp.isnan(_make_poison_solver(lower=True)(upper_only)[0])))
    lower_only = jnp.tril(jnp.ones((4, 4), dtype=jnp.float32), k=-1)
    assert bool(jnp.all(jnp.isnan(_make_poison_solver(lower=False)(lower_only)[0])))

    eye_vals, _ = _poison_zero_solver(jnp.eye(4, dtype=jnp.float32))
    assert float(eye_vals[0]) == float(np.float32(1.0) - np.float32(2.0**-24))


@pytest.mark.parametrize("lower", [True, False])
def test_zero_read_triangle_with_nonzero_other_triangle_is_guarded(lower: bool) -> None:
    """With ``symmetrize_input=False``, a zero read triangle is shifted even if other is nonzero."""
    mat = (
        jnp.triu(jnp.ones((4, 4), dtype=jnp.float32), k=1)
        if lower
        else jnp.tril(jnp.ones((4, 4), dtype=jnp.float32), k=-1)
    )
    poison = _make_poison_solver(lower=lower)
    with jax.debug_nans(True), jax.debug_infs(True), jax.numpy_dtype_promotion("strict"):
        vals, _ = jax.jit(
            lambda x: _eigh_with_solver(x, lower=lower, symmetrize_input=False, solver=poison)
        )(mat)
    assert np.all(np.asarray(vals) == 0.0)


@pytest.mark.parametrize("shape", [(3, 3), (8, 8), (2, 4, 4)])
def test_zero_matrix_with_poison_solver_under_jit_vmap_and_grad(shape: tuple[int, ...]) -> None:
    """All-zero inputs never reach the solver unshifted and give exact zero eigenvalues."""
    zeros = jnp.zeros(shape, dtype=jnp.float32)
    n = shape[-1]
    eye = jnp.broadcast_to(jnp.eye(n, dtype=jnp.float32), shape)

    def _run(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        return _eigh_with_solver(x, solver=_poison_zero_solver)

    with jax.debug_nans(True), jax.debug_infs(True), jax.numpy_dtype_promotion("strict"):
        vals, vecs = jax.jit(_run)(zeros)
        grad_trace = jax.jit(jax.grad(lambda x: jnp.sum(_run(x)[0])))(zeros)
        grad_sq = jax.jit(jax.grad(lambda x: 0.5 * jnp.sum(_run(x)[0] ** 2)))(zeros)

    assert vals.shape == (*shape[:-2], n)
    assert vecs.shape == shape
    assert np.all(np.asarray(vals) == 0.0)
    gram = jnp.matmul(jnp.swapaxes(vecs, -1, -2), vecs, precision=jax.lax.Precision.HIGHEST)
    assert_forward_error(gram, eye, condition=1.0, what="zero eigh orthonormal vecs")
    assert_forward_error(grad_trace, eye, condition=1.0, what="zero eigh trace grad")
    assert np.all(np.asarray(grad_sq) == 0.0)

    if len(shape) == 3:
        with jax.debug_nans(True), jax.debug_infs(True), jax.numpy_dtype_promotion("strict"):
            vmap_vals, _ = jax.jit(jax.vmap(_run))(zeros)
            vmap_grad = jax.jit(jax.vmap(jax.grad(lambda x: jnp.sum(_run(x)[0]))))(zeros)
        assert np.all(np.asarray(vmap_vals) == 0.0)
        assert_forward_error(vmap_grad, eye, condition=1.0, what="zero eigh vmap trace grad")


@pytest.mark.parametrize("shape", [(4, 4), (3, 5, 5)])
def test_nonzero_real_input_matches_jnp_eigh_and_float64_reference(shape: tuple[int, ...]) -> None:
    """Nonzero symmetric matrices are bitwise equal to ``jnp.linalg.eigh`` and match float64."""
    with jax.enable_x64(True):
        a32, a64 = _draw_symmetric_f32_and_f64(shape, seed=11)
        rng = np.random.default_rng(13)
        w32 = jnp.asarray(rng.uniform(0.5, 2.0, size=(*shape[:-2], shape[-1])).astype(np.float32))
        w64 = jnp.asarray(np.asarray(w32, dtype=np.float64), dtype=jnp.float64)

        ref_vals = jnp.linalg.eigh(a64)[0]
        kappa_val = mixed_condition_number(lambda x: jnp.linalg.eigh(x)[0], a64)

        def _ref_grad_fn(x: jax.Array) -> jax.Array:
            return jax.grad(lambda z: jnp.sum(w64 * jnp.linalg.eigh(z)[0]))(x)

        ref_grad = _ref_grad_fn(a64)
        kappa_grad = mixed_condition_number(_ref_grad_fn, a64)

    def _run(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        return _eigh_with_solver(x, solver=_poison_zero_solver)

    with jax.debug_nans(True), jax.debug_infs(True), jax.numpy_dtype_promotion("strict"):
        got_vals_default, got_vecs_default = jax.jit(eigh)(a32)
        ref_vals_32, ref_vecs_32 = jax.jit(jnp.linalg.eigh)(a32)
        got_vals, _ = jax.jit(_run)(a32)
        got_grad = jax.jit(jax.grad(lambda x: jnp.sum(w32 * _run(x)[0])))(a32)

    assert bool(jnp.array_equal(got_vals_default, ref_vals_32))
    assert bool(jnp.array_equal(got_vecs_default, ref_vecs_32))
    assert_forward_error(got_vals, ref_vals, condition=kappa_val, what="nonzero eigh vals")
    assert_forward_error(got_grad, ref_grad, condition=kappa_grad, what="nonzero eigh grad")

    if len(shape) == 3:
        with jax.debug_nans(True), jax.debug_infs(True), jax.numpy_dtype_promotion("strict"):
            vmap_vals, _ = jax.jit(jax.vmap(_run))(a32)
            vmap_grad = jax.jit(jax.vmap(jax.grad(lambda x, w: jnp.sum(w * _run(x)[0]))))(a32, w32)
        assert_forward_error(vmap_vals, ref_vals, condition=kappa_val, what="nonzero vmap vals")
        assert_forward_error(vmap_grad, ref_grad, condition=kappa_grad, what="nonzero vmap grad")


def test_mixed_batch_of_zero_and_nonzero_matrices_under_jit_vmap_and_grad() -> None:
    """Mixed batches guard only zero slices while leaving nonzero slices accurate."""
    with jax.enable_x64(True):
        a32, a64 = _draw_symmetric_f32_and_f64((4, 4), seed=21)
        b32, b64 = _draw_symmetric_f32_and_f64((4, 4), seed=23)
        z32 = jnp.zeros((4, 4), dtype=jnp.float32)
        z64 = jnp.zeros((4, 4), dtype=jnp.float64)
        batch32 = jnp.stack([z32, a32, z32, b32], axis=0)
        batch64 = jnp.stack([z64, a64, z64, b64], axis=0)

        ref_vals = jnp.linalg.eigh(batch64)[0]
        kappa_val = mixed_condition_number(lambda x: jnp.linalg.eigh(x)[0], batch64)
        ref_trace_grad = jnp.broadcast_to(jnp.eye(4, dtype=jnp.float64), (4, 4, 4))

    def _run(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        return _eigh_with_solver(x, solver=_poison_zero_solver)

    with jax.debug_nans(True), jax.debug_infs(True), jax.numpy_dtype_promotion("strict"):
        got_vals, _ = jax.jit(_run)(batch32)
        vmap_vals, _ = jax.jit(jax.vmap(_run))(batch32)
        got_grad = jax.jit(jax.grad(lambda x: jnp.sum(_run(x)[0])))(batch32)
        vmap_grad = jax.jit(jax.vmap(jax.grad(lambda x: jnp.sum(_run(x)[0]))))(batch32)

    assert np.all(np.asarray(got_vals[0]) == 0.0)
    assert np.all(np.asarray(got_vals[2]) == 0.0)
    assert np.all(np.asarray(vmap_vals[0]) == 0.0)
    assert np.all(np.asarray(vmap_vals[2]) == 0.0)
    assert_forward_error(got_vals, ref_vals, condition=kappa_val, what="mixed batch vals")
    assert_forward_error(vmap_vals, ref_vals, condition=kappa_val, what="mixed vmap vals")
    assert_forward_error(got_grad, ref_trace_grad, condition=1.0, what="mixed batch trace grad")
    assert_forward_error(vmap_grad, ref_trace_grad, condition=1.0, what="mixed vmap trace grad")


def test_complex_zero_nonzero_and_mixed_batch_under_jit_vmap_and_grad() -> None:
    """Complex Hermitian inputs guard zeros and match ``complex128`` values and gradients."""
    with jax.enable_x64(True):
        h32, h64 = _draw_hermitian_c64_and_c128((4, 4), seed=31)
        zc32 = jnp.zeros((4, 4), dtype=jnp.complex64)
        zc64 = jnp.zeros((4, 4), dtype=jnp.complex128)
        batch32 = jnp.stack([zc32, h32], axis=0)
        batch64 = jnp.stack([zc64, h64], axis=0)

        rng = np.random.default_rng(37)
        w32 = jnp.asarray(rng.uniform(0.5, 2.0, size=(4,)).astype(np.float32))
        w64 = jnp.asarray(np.asarray(w32, dtype=np.float64), dtype=jnp.float64)

        ref_batch_vals = jnp.linalg.eigh(batch64)[0]
        kappa_val = mixed_condition_number(
            lambda r, i: jnp.linalg.eigh(_make_hermitian(r, i))[0],
            jnp.real(batch64),
            jnp.imag(batch64),
        )

        re64 = jnp.real(h64)
        im64 = jnp.imag(h64)

        def _ref_grad_parts(re: jax.Array, im: jax.Array) -> tuple[jax.Array, jax.Array]:
            g = jax.grad(
                lambda r, i: jnp.sum(w64 * jnp.linalg.eigh(_make_hermitian(r, i))[0]),
                argnums=(0, 1),
            )(re, im)
            return g[0], g[1]

        ref_grad = _ref_grad_parts(re64, im64)
        kappa_grad = mixed_condition_number(_ref_grad_parts, re64, im64)

    def _run(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        return _eigh_with_solver(x, solver=_poison_zero_solver)

    with jax.debug_nans(True), jax.debug_infs(True), jax.numpy_dtype_promotion("strict"):
        got_vals, got_vecs = jax.jit(_run)(batch32)
        vmap_vals, _ = jax.jit(jax.vmap(_run))(batch32)
        got_grad_nz = jax.jit(
            jax.grad(
                lambda r, i: jnp.sum(w32 * _run(_make_hermitian(r, i))[0]),
                argnums=(0, 1),
            )
        )(jnp.real(h32), jnp.imag(h32))
        got_grad_zero = jax.jit(
            jax.grad(
                lambda r, i: jnp.sum(_run(_make_hermitian(r, i))[0]),
                argnums=(0, 1),
            )
        )(jnp.zeros((4, 4), dtype=jnp.float32), jnp.zeros((4, 4), dtype=jnp.float32))

    assert got_vals.dtype == jnp.float32
    assert got_vecs.dtype == jnp.complex64
    assert np.all(np.asarray(got_vals[0]) == 0.0)
    assert np.all(np.asarray(vmap_vals[0]) == 0.0)
    assert_forward_error(got_vals, ref_batch_vals, condition=kappa_val, what="complex batch vals")
    assert_forward_error(vmap_vals, ref_batch_vals, condition=kappa_val, what="complex vmap vals")
    assert_forward_error(got_grad_nz, ref_grad, condition=kappa_grad, what="complex nz grad")
    assert_forward_error(
        got_grad_zero[0], jnp.eye(4, dtype=jnp.float32), condition=1.0, what="complex zero re grad"
    )
    assert np.all(np.asarray(got_grad_zero[1]) == 0.0)


def test_skew_symmetric_input_with_symmetrize_is_guarded() -> None:
    """A skew-symmetric matrix symmetrizes to zero and must still be shifted before solving."""
    skew = jnp.array([[0.0, 2.0, -1.0], [-2.0, 0.0, 3.0], [1.0, -3.0, 0.0]], dtype=jnp.float32)
    with jax.debug_nans(True), jax.debug_infs(True), jax.numpy_dtype_promotion("strict"):
        vals, _ = jax.jit(
            lambda x: _eigh_with_solver(x, symmetrize_input=True, solver=_poison_zero_solver)
        )(skew)
    assert np.all(np.asarray(vals) == 0.0)


def test_implementation_forwarding_empty_promotion_nan_and_validation() -> None:
    """Cover solver choice, empty shape, dtype promotion, NaN propagation, and errors."""
    spec = jax.ShapeDtypeStruct((4, 4), jnp.float32)

    def _qr_eigh(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        return eigh(
            x,
            implementation=jax.lax.linalg.EighImplementation.QR,
            symmetrize_input=False,
        )

    text = jax.export.export(jax.jit(_qr_eigh), platforms=["cuda"])(spec).mlir_module()
    assert "syevd" in text

    upper = jnp.array([[2.0, 1.0], [99.0, 2.0]], dtype=jnp.float32)
    vals_u, _ = eigh(upper, lower=False, symmetrize_input=False)
    assert_forward_error(vals_u, np.array([1.0, 3.0]), condition=1.0, what="upper triangle eigh")

    empty = jnp.zeros((0, 0), dtype=jnp.float32)
    vals_e, vecs_e = jax.jit(eigh)(empty)
    assert vals_e.shape == (0,)
    assert vecs_e.shape == (0, 0)

    for dtype in (jnp.int32, jnp.float16, jnp.bfloat16):
        arr = jnp.asarray([[3, 0], [0, 1]], dtype=dtype)
        with jax.numpy_dtype_promotion("strict"):
            vals_p, _ = jax.jit(eigh)(arr)
        assert vals_p.dtype == jnp.float32
        assert_forward_error(vals_p, np.array([1.0, 3.0]), condition=1.0, what=f"promote {dtype}")

    mat_nan = jnp.array([[1.0, jnp.nan], [jnp.nan, 2.0]], dtype=jnp.float32)
    assert bool(jnp.any(jnp.isnan(eigh(mat_nan)[0])))

    with pytest.raises(ValueError, match="square matrices"):
        eigh(jnp.ones((3,), dtype=jnp.float32))
    with pytest.raises(ValueError, match="square matrices"):
        eigh(jnp.ones((3, 4), dtype=jnp.float32))
    assert "solver" not in eigh.__code__.co_varnames


def _poison_gpu_allocator_with_nans() -> None:
    """Fill GPU allocator buckets with NaN arrays of varied sizes and release them."""
    buffers: list[jax.Array] = []
    for n in (8, 16, 20, 32, 40, 64, 128, 256, 512, 1024):
        buffers.append(jnp.full((n, n), jnp.nan, dtype=jnp.float32))
        buffers.append(jnp.full((4, n, n), jnp.nan, dtype=jnp.float32))
    buffers.append(jnp.full((1 << 20,), jnp.nan, dtype=jnp.float32))
    for buf in buffers:
        buf.block_until_ready()
    buffers.clear()
    gc.collect()


@pytest.mark.gpu
@pytest.mark.skipif(
    jax.default_backend() != "gpu",
    reason="cuSOLVER syevd workspace NaN reproduction requires a GPU backend",
)
def test_gpu_zero_matrix_after_nan_filled_memory() -> None:
    """Zero matrices stay finite on GPU after allocator memory held NaNs (cupy#6539)."""
    jit_sv = jax.jit(singular_values)
    jit_sqrtm = jax.jit(matrix_sqrtm)
    jit_log_spd = jax.jit(matrix_log_spd)
    eps = 1e-8

    for size in (8, 20, 40, 64):
        z = jnp.zeros((size, size), dtype=jnp.float32)
        for _ in range(6):
            _poison_gpu_allocator_with_nans()
            vals = jit_sv(z).block_until_ready()
            assert bool(jnp.all(jnp.isfinite(vals)))
            assert np.all(np.asarray(vals) == 0.0)

    # Mixed batch: zero and nonzero matrices together.
    mixed = jnp.stack(
        [
            jnp.zeros((40, 40), dtype=jnp.float32),
            jnp.eye(40, dtype=jnp.float32),
            jnp.zeros((40, 40), dtype=jnp.float32),
            2.0 * jnp.eye(40, dtype=jnp.float32),
        ],
        axis=0,
    )
    for _ in range(6):
        _poison_gpu_allocator_with_nans()
        vals = jit_sv(mixed).block_until_ready()
        assert bool(jnp.all(jnp.isfinite(vals)))
        assert np.all(np.asarray(vals[0]) == 0.0)
        assert np.all(np.asarray(vals[2]) == 0.0)

    for size in (40, 64):
        z = jnp.zeros((size, size), dtype=jnp.float32)
        eye = np.eye(size, dtype=np.float64)
        for _ in range(6):
            _poison_gpu_allocator_with_nans()
            s = jit_sqrtm(z).block_until_ready()
            log_m = jit_log_spd(z).block_until_ready()
            assert bool(jnp.all(jnp.isfinite(s)))
            assert bool(jnp.all(jnp.isfinite(log_m)))
            assert_forward_error(s, np.sqrt(eps) * eye, condition=1.0, what=f"gpu sqrtm {size}")
            assert_forward_error(
                log_m, np.log(eps) * eye, condition=1.0, what=f"gpu log_spd {size}"
            )

    # Zero read triangle with nonzero unread triangle under symmetrize_input=False.
    for lower in (True, False):
        mat = (
            jnp.triu(jnp.ones((40, 40), dtype=jnp.float32), k=1)
            if lower
            else jnp.tril(jnp.ones((40, 40), dtype=jnp.float32), k=-1)
        )
        jit_tri = jax.jit(lambda x, lo=lower: eigh(x, lower=lo, symmetrize_input=False)[0])
        for _ in range(6):
            _poison_gpu_allocator_with_nans()
            vals = jit_tri(mat).block_until_ready()
            assert bool(jnp.all(jnp.isfinite(vals)))
            assert np.all(np.asarray(vals) == 0.0)
