"""Tests for ``substrax.math.singular_values`` and its cyclic symmetric embedding."""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from substrax.math import singular_values
from substrax.math.svd import _values_by_embedding  # pyright: ignore[reportPrivateUsage]
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number


def _ref_singular_values(a: jax.Array) -> jax.Array:
    """Reference singular values via ``jnp.linalg.svd(..., compute_uv=False)``."""
    return jnp.linalg.svd(a, compute_uv=False)


def _draw_f32_and_f64(shape: tuple[int, ...], *, seed: int) -> tuple[jax.Array, jax.Array]:
    """Draw one ``float32`` array and its exact widened ``float64`` twin (requires x64 active)."""
    rng = np.random.default_rng(seed)
    arr32 = rng.standard_normal(shape).astype(np.float32)
    return jnp.asarray(arr32, dtype=jnp.float32), jnp.asarray(arr32, dtype=jnp.float64)


def _draw_weights_f32_and_f64(shape: tuple[int, ...], *, seed: int) -> tuple[jax.Array, jax.Array]:
    """Draw distinct positive weights in ``float32`` and their exact ``float64`` twin."""
    rng = np.random.default_rng(seed)
    w32 = rng.uniform(0.5, 2.5, size=shape).astype(np.float32)
    return jnp.asarray(w32, dtype=jnp.float32), jnp.asarray(w32, dtype=jnp.float64)


def _orth_matrix(dim: int, *, seed: int) -> np.ndarray:
    """Deterministic orthogonal matrix in ``float64``."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    return q.astype(np.float64)


def _sum_singular_values(a: jax.Array) -> jax.Array:
    """Scalar reduction of ``singular_values`` for gradient export checks."""
    return jnp.sum(singular_values(a))


def test_cuda_export_positive_control_jnp_svd_emits_jacobi_solver() -> None:
    """Positive control: ``jnp.linalg.svd(..., compute_uv=False)`` emits ``gesvdj`` on CUDA."""
    spec = jax.ShapeDtypeStruct((4, 4), jnp.float32)
    text = jax.export.export(jax.jit(_ref_singular_values), platforms=["cuda"])(spec).mlir_module()
    assert "gesvdj" in text


@pytest.mark.parametrize("shape", [(4, 4), (6, 3), (3, 6), (8, 5, 4)])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.complex64])
def test_cuda_and_rocm_exports_emit_qr_eigensolver(
    shape: tuple[int, ...],
    dtype: jnp.dtype,
) -> None:
    """CUDA and ROCm exports lower ``singular_values`` to QR ``eigh`` without ``gesvdj``."""
    spec = jax.ShapeDtypeStruct(shape, dtype)
    for platform in ("cuda", "rocm"):
        text = jax.export.export(jax.jit(singular_values), platforms=[platform])(spec).mlir_module()
        assert "gesvdj" not in text
        assert "syevd" in text or "heevd" in text


def test_multi_platform_and_tpu_exports_succeed() -> None:
    """TPU-only, CPU-only, and combined TPU/CPU/CUDA exports succeed with no ``gesvdj``."""
    spec = jax.ShapeDtypeStruct((6, 4), jnp.float32)
    for platforms in (["tpu"], ["cpu"], ["tpu", "cpu", "cuda"]):
        text = jax.export.export(jax.jit(singular_values), platforms=platforms)(spec).mlir_module()
        assert "gesvdj" not in text

    grad_fn = jax.jit(jax.grad(_sum_singular_values))
    for platforms in (["cuda"], ["tpu", "cpu", "cuda"]):
        grad_text = jax.export.export(grad_fn, platforms=platforms)(spec).mlir_module()
        assert "gesvdj" not in grad_text


@pytest.mark.parametrize("impl_name", ["embedding", "public"])
@pytest.mark.parametrize(
    ("shape", "seed"),
    [
        ((4, 4), 11),
        ((7, 3), 13),
        ((3, 7), 17),
        ((3, 5, 4), 19),
        ((2, 3, 4, 3), 23),
    ],
)
def test_values_grad_jvp_and_hvp_accuracy_against_float64_reference(
    impl_name: str,
    shape: tuple[int, ...],
    seed: int,
) -> None:
    """Values, ``grad``, ``jvp``, and HVP meet LAPACK accuracy in ``float32`` and ``float64``."""
    impl: Callable[[jax.Array], jax.Array] = (
        _values_by_embedding if impl_name == "embedding" else singular_values
    )
    sv_shape = (*shape[:-2], min(shape[-2:]))

    with jax.enable_x64(True):
        a32, a64 = _draw_f32_and_f64(shape, seed=seed)
        v32, v64 = _draw_f32_and_f64(shape, seed=seed + 100)
        w32, w64 = _draw_weights_f32_and_f64(sv_shape, seed=seed + 200)

        def ref_grad_fn(x: jax.Array) -> jax.Array:
            return jax.grad(lambda z: jnp.sum(w64 * _ref_singular_values(z)))(x)

        def ref_jvp_fn(x: jax.Array, t: jax.Array) -> jax.Array:
            return jax.jvp(_ref_singular_values, (x,), (t,))[1]

        def ref_hvp_fn(x: jax.Array, t: jax.Array) -> jax.Array:
            return jax.jvp(ref_grad_fn, (x,), (t,))[1]

        ref_val = _ref_singular_values(a64)
        ref_grad = ref_grad_fn(a64)
        ref_jvp = ref_jvp_fn(a64, v64)
        ref_hvp = ref_hvp_fn(a64, v64)

        kappa_val = mixed_condition_number(_ref_singular_values, a64)
        kappa_grad = mixed_condition_number(ref_grad_fn, a64)
        kappa_jvp = mixed_condition_number(ref_jvp_fn, a64, v64)
        kappa_hvp = mixed_condition_number(ref_hvp_fn, a64, v64)

        with jax.debug_nans(True), jax.debug_infs(True), jax.numpy_dtype_promotion("strict"):
            got_val64 = jax.jit(impl)(a64)
            got_grad64 = jax.jit(jax.grad(lambda z: jnp.sum(w64 * impl(z))))(a64)
            got_jvp64 = jax.jit(lambda x, t: jax.jvp(impl, (x,), (t,))[1])(a64, v64)
            got_hvp64 = jax.jit(
                lambda x, t: jax.jvp(jax.grad(lambda z: jnp.sum(w64 * impl(z))), (x,), (t,))[1]
            )(a64, v64)

        assert got_val64.dtype == jnp.float64
        assert got_grad64.dtype == jnp.float64
        assert got_jvp64.dtype == jnp.float64
        assert got_hvp64.dtype == jnp.float64
        assert_forward_error(got_val64, ref_val, condition=kappa_val, what=f"{impl_name} f64 val")
        assert_forward_error(
            got_grad64, ref_grad, condition=kappa_grad, what=f"{impl_name} f64 grad"
        )
        assert_forward_error(got_jvp64, ref_jvp, condition=kappa_jvp, what=f"{impl_name} f64 jvp")
        assert_forward_error(got_hvp64, ref_hvp, condition=kappa_hvp, what=f"{impl_name} f64 hvp")

    with jax.debug_nans(True), jax.debug_infs(True), jax.numpy_dtype_promotion("strict"):
        got_val32 = jax.jit(impl)(a32)
        got_grad32 = jax.jit(jax.grad(lambda z: jnp.sum(w32 * impl(z))))(a32)
        got_jvp32 = jax.jit(lambda x, t: jax.jvp(impl, (x,), (t,))[1])(a32, v32)
        got_hvp32 = jax.jit(
            lambda x, t: jax.jvp(jax.grad(lambda z: jnp.sum(w32 * impl(z))), (x,), (t,))[1]
        )(a32, v32)

    assert got_val32.dtype == jnp.float32
    assert got_grad32.dtype == jnp.float32
    assert got_jvp32.dtype == jnp.float32
    assert got_hvp32.dtype == jnp.float32
    assert_forward_error(got_val32, ref_val, condition=kappa_val, what=f"{impl_name} f32 val")
    assert_forward_error(got_grad32, ref_grad, condition=kappa_grad, what=f"{impl_name} f32 grad")
    assert_forward_error(got_jvp32, ref_jvp, condition=kappa_jvp, what=f"{impl_name} f32 jvp")
    assert_forward_error(got_hvp32, ref_hvp, condition=kappa_hvp, what=f"{impl_name} f32 hvp")


@pytest.mark.parametrize("impl_name", ["embedding", "public"])
@pytest.mark.parametrize("shape", [(4, 5, 3), (3, 3, 5)])
def test_vmap_and_vmap_grad_match_float64_reference(
    impl_name: str,
    shape: tuple[int, ...],
) -> None:
    """``jax.vmap`` and ``jax.vmap(jax.grad(...))`` match the float64 reference."""
    impl: Callable[[jax.Array], jax.Array] = (
        _values_by_embedding if impl_name == "embedding" else singular_values
    )
    sv_len = min(shape[-2:])

    with jax.enable_x64(True):
        a32, a64 = _draw_f32_and_f64(shape, seed=41)
        w32, w64 = _draw_weights_f32_and_f64((sv_len,), seed=43)

        ref_val = _ref_singular_values(a64)
        kappa_val = mixed_condition_number(_ref_singular_values, a64)

        def ref_batch_grad(x: jax.Array) -> jax.Array:
            return jax.vmap(jax.grad(lambda z: jnp.sum(w64 * _ref_singular_values(z))))(x)

        ref_grad = ref_batch_grad(a64)
        kappa_grad = mixed_condition_number(ref_batch_grad, a64)

    with jax.debug_nans(True), jax.debug_infs(True), jax.numpy_dtype_promotion("strict"):
        got_val = jax.jit(jax.vmap(impl))(a32)
        got_grad = jax.jit(jax.vmap(jax.grad(lambda z: jnp.sum(w32 * impl(z)))))(a32)

    assert_forward_error(got_val, ref_val, condition=kappa_val, what=f"{impl_name} vmap val")
    assert_forward_error(got_grad, ref_grad, condition=kappa_grad, what=f"{impl_name} vmap grad")


@pytest.mark.parametrize("impl_name", ["embedding", "public"])
@pytest.mark.parametrize("shape", [(3, 3), (5, 2), (2, 5), (2, 4, 3)])
def test_zero_matrix_values_and_gradients_under_debug_nans(
    impl_name: str,
    shape: tuple[int, ...],
) -> None:
    """Zero matrices yield exact zero singular values and zero finite gradients."""
    impl: Callable[[jax.Array], jax.Array] = (
        _values_by_embedding if impl_name == "embedding" else singular_values
    )
    zeros = jnp.zeros(shape, dtype=jnp.float32)

    with jax.debug_nans(True), jax.debug_infs(True), jax.numpy_dtype_promotion("strict"):
        vals = jax.jit(impl)(zeros)
        grad_sum = jax.jit(jax.grad(lambda z: jnp.sum(impl(z))))(zeros)
        grad_sq = jax.jit(jax.grad(lambda z: 0.5 * jnp.sum(impl(z) ** 2)))(zeros)

    # Exact zero input produces exact zero singular values and zero Frobenius gradient.
    assert vals.shape == (*shape[:-2], min(shape[-2:]))
    assert np.all(np.asarray(vals) == 0.0)
    assert grad_sum.shape == shape
    assert bool(jnp.all(jnp.isfinite(grad_sum)))
    assert np.all(np.asarray(grad_sq) == 0.0)


@pytest.mark.parametrize("impl_name", ["embedding", "public"])
def test_repeated_singular_values_values_and_gradients_under_debug_nans(impl_name: str) -> None:
    """Repeated singular values keep accurate values and exact nuclear/Frobenius gradients."""
    impl: Callable[[jax.Array], jax.Array] = (
        _values_by_embedding if impl_name == "embedding" else singular_values
    )
    with jax.enable_x64(True):
        u_np = _orth_matrix(5, seed=51)[:, :4]
        v_np = _orth_matrix(4, seed=53)
        s_true = np.array([4.0, 4.0, 1.5, 1.5], dtype=np.float64)
        a_np = (u_np * s_true[None, :]) @ v_np.T
        a64 = jnp.asarray(a_np, dtype=jnp.float64)
        # Nuclear norm sum(s) has unique gradient U V^T even on repeated positive clusters.
        nuclear_grad_ref = u_np @ v_np.T

        with jax.debug_nans(True), jax.debug_infs(True), jax.numpy_dtype_promotion("strict"):
            vals = jax.jit(impl)(a64)
            grad_nuclear = jax.jit(jax.grad(lambda z: jnp.sum(impl(z))))(a64)
            grad_frob = jax.jit(jax.grad(lambda z: 0.5 * jnp.sum(impl(z) ** 2)))(a64)

        assert_forward_error(vals, s_true, condition=1.0, what=f"{impl_name} repeated vals")
        assert_forward_error(
            grad_nuclear,
            nuclear_grad_ref,
            condition=1.0,
            what=f"{impl_name} repeated nuclear grad",
        )
        assert_forward_error(
            grad_frob,
            a_np,
            condition=1.0,
            what=f"{impl_name} repeated frobenius grad",
        )


@pytest.mark.parametrize("impl_name", ["embedding", "public"])
@pytest.mark.parametrize(("rows", "cols", "rank"), [(4, 4, 2), (6, 3, 1), (3, 6, 2)])
def test_rank_deficient_values_and_gradients_under_debug_nans(
    impl_name: str,
    rows: int,
    cols: int,
    rank: int,
) -> None:
    """Rank-deficient inputs yield accurate singular values and finite gradients."""
    impl: Callable[[jax.Array], jax.Array] = (
        _values_by_embedding if impl_name == "embedding" else singular_values
    )
    k = min(rows, cols)
    with jax.enable_x64(True):
        u_np = _orth_matrix(rows, seed=61)[:, :k]
        v_np = _orth_matrix(cols, seed=63)[:, :k]
        active = np.linspace(3.0, 1.0, rank, dtype=np.float64)
        s_true = np.concatenate([active, np.zeros(k - rank, dtype=np.float64)])
        a_np = (u_np * s_true[None, :]) @ v_np.T
        a64 = jnp.asarray(a_np, dtype=jnp.float64)

        with jax.debug_nans(True), jax.debug_infs(True), jax.numpy_dtype_promotion("strict"):
            vals = jax.jit(impl)(a64)
            grad_sum = jax.jit(jax.grad(lambda z: jnp.sum(impl(z))))(a64)
            grad_frob = jax.jit(jax.grad(lambda z: 0.5 * jnp.sum(impl(z) ** 2)))(a64)

        assert bool(jnp.all(vals >= 0.0))
        assert_forward_error(vals, s_true, condition=1.0, what=f"{impl_name} rank-{rank} vals")
        assert bool(jnp.all(jnp.isfinite(grad_sum)))
        assert_forward_error(
            grad_frob,
            a_np,
            condition=1.0,
            what=f"{impl_name} rank-{rank} frobenius grad",
        )


def test_hvp_is_non_finite_on_zero_and_repeated_matching_jnp_svd() -> None:
    """Documented HVP degeneracy: zero and repeated inputs yield non-finite HVPs."""
    v = jnp.ones((3, 3), dtype=jnp.float32)
    for mat in (jnp.zeros((3, 3), dtype=jnp.float32), jnp.eye(3, dtype=jnp.float32)):
        _, hvp_emb = jax.jvp(jax.grad(lambda z: jnp.sum(_values_by_embedding(z))), (mat,), (v,))
        _, hvp_ref = jax.jvp(jax.grad(lambda z: jnp.sum(_ref_singular_values(z))), (mat,), (v,))
        assert not bool(jnp.all(jnp.isfinite(hvp_emb)))
        assert not bool(jnp.all(jnp.isfinite(hvp_ref)))


@pytest.mark.parametrize("impl_name", ["embedding", "public"])
@pytest.mark.parametrize("shape", [(4, 4), (5, 3), (3, 5)])
def test_complex_values_and_gradients_against_complex128_reference(
    impl_name: str,
    shape: tuple[int, ...],
) -> None:
    """Complex inputs return real singular values matching ``jnp.linalg.svd``."""
    impl: Callable[[jax.Array], jax.Array] = (
        _values_by_embedding if impl_name == "embedding" else singular_values
    )
    sv_len = min(shape)
    with jax.enable_x64(True):
        re32, re64 = _draw_f32_and_f64(shape, seed=71)
        im32, im64 = _draw_f32_and_f64(shape, seed=73)
        w32, w64 = _draw_weights_f32_and_f64((sv_len,), seed=79)

        def ref_from_parts(re: jax.Array, im: jax.Array) -> jax.Array:
            return _ref_singular_values(jax.lax.complex(re, im))

        def ref_grad_parts(re: jax.Array, im: jax.Array) -> tuple[jax.Array, jax.Array]:
            g = jax.grad(lambda r, i: jnp.sum(w64 * ref_from_parts(r, i)), argnums=(0, 1))(re, im)
            return g[0], g[1]

        ref_val = ref_from_parts(re64, im64)
        ref_grad = ref_grad_parts(re64, im64)
        kappa_val = mixed_condition_number(ref_from_parts, re64, im64)
        kappa_grad = mixed_condition_number(ref_grad_parts, re64, im64)

        got_val64 = jax.jit(impl)(jax.lax.complex(re64, im64))
        assert got_val64.dtype == jnp.float64
        assert_forward_error(got_val64, ref_val, condition=kappa_val, what=f"{impl_name} c128 val")

    with jax.debug_nans(True), jax.debug_infs(True), jax.numpy_dtype_promotion("strict"):
        got_val32 = jax.jit(impl)(jax.lax.complex(re32, im32))
        got_grad32 = jax.jit(
            jax.grad(
                lambda r, i: jnp.sum(w32 * impl(jax.lax.complex(r, i))),
                argnums=(0, 1),
            )
        )(re32, im32)

    assert got_val32.dtype == jnp.float32
    assert_forward_error(got_val32, ref_val, condition=kappa_val, what=f"{impl_name} c64 val")
    assert_forward_error(got_grad32, ref_grad, condition=kappa_grad, what=f"{impl_name} c64 grad")


@pytest.mark.parametrize("shape", [(0, 0), (3, 0), (0, 4), (2, 0, 3)])
def test_empty_matrix_dimensions_values_and_gradients(shape: tuple[int, ...]) -> None:
    """Zero-size matrix dimensions return empty singular values and matching zero-size gradients."""
    empty = jnp.zeros(shape, dtype=jnp.float32)
    expected_sv_shape = (*shape[:-2], min(shape[-2:]))

    for fn in (_values_by_embedding, singular_values):
        with jax.debug_nans(True), jax.debug_infs(True), jax.numpy_dtype_promotion("strict"):
            vals = jax.jit(fn)(empty)
            grad = jax.jit(jax.grad(lambda z, op=fn: jnp.sum(op(z))))(empty)
        assert vals.shape == expected_sv_shape
        assert vals.dtype == jnp.float32
        assert grad.shape == shape
        assert grad.dtype == jnp.float32


@pytest.mark.parametrize("dtype", [jnp.int32, jnp.float16, jnp.bfloat16])
def test_integer_and_narrow_float_dtypes_promote_to_float32(dtype: jnp.dtype) -> None:
    """Integer and narrow float inputs promote cleanly to ``float32``."""
    base = np.array([[3, 0], [0, 1], [0, 0]], dtype=np.float64)
    arr = jnp.asarray(base, dtype=dtype)
    with jax.numpy_dtype_promotion("strict"):
        vals = jax.jit(singular_values)(arr)
    assert vals.dtype == jnp.float32
    assert_forward_error(vals, np.array([3.0, 1.0]), condition=1.0, what=f"promote {dtype}")


def test_input_validation_and_nan_propagation() -> None:
    """Arrays with fewer than two dimensions raise ``ValueError`` and ``NaN`` propagates."""
    for bad in (jnp.asarray(1.0, dtype=jnp.float32), jnp.ones((4,), dtype=jnp.float32)):
        with pytest.raises(ValueError, match="at least 2 dimensions"):
            singular_values(bad)

    mat_nan = jnp.array([[1.0, jnp.nan], [0.0, 2.0]], dtype=jnp.float32)
    assert bool(jnp.any(jnp.isnan(_values_by_embedding(mat_nan))))
    assert bool(jnp.any(jnp.isnan(singular_values(mat_nan))))
