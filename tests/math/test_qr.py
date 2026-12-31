"""Tests for ``substrax.math.qr`` full-precision derivative rules."""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.extend.core
import jax.numpy as jnp
import numpy as np
import pytest

from substrax.math import qr
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number


def _unstated_inexact_dot_generals(jaxpr: jax.extend.core.Jaxpr) -> list[object]:
    """Return precision params of inexact ``dot_general`` eqns lacking ``Precision.HIGHEST``."""
    offenders: list[object] = []
    highest = jax.lax.Precision.HIGHEST
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "dot_general":
            has_inexact = any(
                (dtype := getattr(var.aval, "dtype", None)) is not None
                and jnp.issubdtype(dtype, jnp.inexact)
                for var in eqn.invars
            )
            if has_inexact:
                prec = eqn.params.get("precision")
                if prec not in {highest, (highest, highest)}:
                    offenders.append(prec)
        for sub_jaxpr in jax.extend.core.jaxprs_in_params(eqn.params):
            offenders.extend(_unstated_inexact_dot_generals(sub_jaxpr))
    return offenders


def _draw_f32_and_f64(shape: tuple[int, ...], *, seed: int) -> tuple[jax.Array, jax.Array]:
    """Draw a well-conditioned ``float32`` matrix (or batch) and its exact ``float64`` twin."""
    rng = np.random.default_rng(seed)
    arr32 = rng.standard_normal(shape).astype(np.float32)
    return jnp.asarray(arr32, dtype=jnp.float32), jnp.asarray(arr32, dtype=jnp.float64)


def _ref_qr_tuple(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Return ``jnp.linalg.qr(x)`` as a plain ``(q, r)`` tuple matching ``substrax.math.qr``."""
    q, r = jnp.linalg.qr(x)
    return q, r


def _split_complex_pair(
    q: jax.Array, r: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Split complex ``(q, r)`` factors into real floating leaves for ``assert_forward_error``."""
    return jnp.real(q), jnp.imag(q), jnp.real(r), jnp.imag(r)


def _real_scalar_loss(
    qr_fn: Callable[[jax.Array], tuple[jax.Array, jax.Array]],
    x: jax.Array,
    wq: jax.Array,
    wr: jax.Array,
) -> jax.Array:
    """Weighted linear scalar loss over both ``Q`` and ``R`` factors."""
    q, r = qr_fn(x)
    return jnp.sum(wq * q) + jnp.sum(wr * r)


def _complex_scalar_loss(
    qr_fn: Callable[[jax.Array], tuple[jax.Array, jax.Array]],
    re: jax.Array,
    im: jax.Array,
    wq: jax.Array,
    wr: jax.Array,
) -> jax.Array:
    """Real scalar loss over complex ``Q`` and ``R`` factors."""
    q, r = qr_fn(jax.lax.complex(re, im))
    return jnp.sum(wq * jnp.real(q) + wq * jnp.imag(q)) + jnp.sum(
        wr * jnp.real(r) + wr * jnp.imag(r)
    )


def _scan_loss(
    qr_fn: Callable[[jax.Array], tuple[jax.Array, jax.Array]],
    x: jax.Array,
    wq: jax.Array,
    wr: jax.Array,
) -> jax.Array:
    """Two-step ``lax.scan`` invoking ``qr_fn`` inside the scanned body."""

    def _body(carry: jax.Array, _: None) -> tuple[jax.Array, None]:
        return carry + _real_scalar_loss(qr_fn, x, wq, wr), None

    total, _ = jax.lax.scan(_body, jnp.zeros((), dtype=x.dtype), None, length=2)
    return total


@pytest.mark.parametrize("shape", [(6, 4), (4, 4), (3, 6), (2, 3, 6)])
def test_positive_control_jnp_qr_and_context_manager_leak_unstated_precision(
    shape: tuple[int, ...],
) -> None:
    """Positive control: ``jnp.linalg.qr`` and a context manager leave unstated products."""
    m, n = shape[-2:]
    k = min(m, n)
    x = jax.random.normal(jax.random.key(0), shape, dtype=jnp.float32)
    wq = jax.random.normal(jax.random.key(1), (*shape[:-2], m, k), dtype=jnp.float32)
    wr = jax.random.normal(jax.random.key(2), (*shape[:-2], k, n), dtype=jnp.float32)

    def _raw(z: jax.Array) -> jax.Array:
        return _real_scalar_loss(jnp.linalg.qr, z, wq, wr)

    def _with_context(z: jax.Array) -> jax.Array:
        with jax.default_matmul_precision("highest"):
            return _real_scalar_loss(jnp.linalg.qr, z, wq, wr)

    assert _unstated_inexact_dot_generals(jax.make_jaxpr(jax.grad(_raw))(x).jaxpr)
    assert _unstated_inexact_dot_generals(jax.make_jaxpr(jax.grad(jax.jit(_with_context)))(x).jaxpr)


@pytest.mark.parametrize("shape", [(6, 4), (4, 4), (3, 6), (2, 3, 6)])
def test_all_derivative_transforms_state_highest_precision_real(shape: tuple[int, ...]) -> None:
    """Every inexact ``dot_general`` across grad, jit, checkpoint, scan, and HVP states HIGHEST."""
    m, n = shape[-2:]
    k = min(m, n)
    x = jax.random.normal(jax.random.key(10), shape, dtype=jnp.float32)
    v = jax.random.normal(jax.random.key(11), shape, dtype=jnp.float32)
    wq = jax.random.normal(jax.random.key(12), (*shape[:-2], m, k), dtype=jnp.float32)
    wr = jax.random.normal(jax.random.key(13), (*shape[:-2], k, n), dtype=jnp.float32)

    def _loss(z: jax.Array) -> jax.Array:
        return _real_scalar_loss(qr, z, wq, wr)

    jaxprs = {
        "grad": jax.make_jaxpr(jax.grad(_loss))(x).jaxpr,
        "grad(jit)": jax.make_jaxpr(jax.grad(jax.jit(_loss)))(x).jaxpr,
        "grad(checkpoint)": jax.make_jaxpr(jax.grad(jax.checkpoint(_loss)))(x).jaxpr,
        "grad(scan)": jax.make_jaxpr(jax.grad(lambda z: _scan_loss(qr, z, wq, wr)))(x).jaxpr,
        "hvp": jax.make_jaxpr(lambda z, t: jax.jvp(jax.grad(_loss), (z,), (t,))[1])(x, v).jaxpr,
        "hvp(jit)": jax.make_jaxpr(lambda z, t: jax.jvp(jax.grad(jax.jit(_loss)), (z,), (t,))[1])(
            x, v
        ).jaxpr,
    }
    for name, jaxpr in jaxprs.items():
        offenders = _unstated_inexact_dot_generals(jaxpr)
        assert not offenders, f"{name} for {shape} emitted unstated dot_general: {offenders}"


@pytest.mark.parametrize("shape", [(5, 3), (3, 3), (3, 5)])
def test_all_derivative_transforms_state_highest_precision_complex(shape: tuple[int, ...]) -> None:
    """Complex ``qr`` derivatives also state ``Precision.HIGHEST`` across all AD transforms."""
    m, n = shape
    k = min(m, n)
    xr = jax.random.normal(jax.random.key(20), shape, dtype=jnp.float32)
    xi = jax.random.normal(jax.random.key(21), shape, dtype=jnp.float32)
    vr = jax.random.normal(jax.random.key(22), shape, dtype=jnp.float32)
    vi = jax.random.normal(jax.random.key(23), shape, dtype=jnp.float32)
    wq = jax.random.normal(jax.random.key(24), (m, k), dtype=jnp.float32)
    wr = jax.random.normal(jax.random.key(25), (k, n), dtype=jnp.float32)

    def _loss(r: jax.Array, i: jax.Array) -> jax.Array:
        return _complex_scalar_loss(qr, r, i, wq, wr)

    grad_fn = jax.grad(_loss, argnums=(0, 1))
    jaxprs = {
        "grad": jax.make_jaxpr(grad_fn)(xr, xi).jaxpr,
        "grad(jit)": jax.make_jaxpr(jax.grad(jax.jit(_loss), argnums=(0, 1)))(xr, xi).jaxpr,
        "grad(checkpoint)": jax.make_jaxpr(jax.grad(jax.checkpoint(_loss), argnums=(0, 1)))(
            xr, xi
        ).jaxpr,
        "hvp": jax.make_jaxpr(lambda r, i, tr, ti: jax.jvp(grad_fn, (r, i), (tr, ti))[1])(
            xr, xi, vr, vi
        ).jaxpr,
    }
    for name, jaxpr in jaxprs.items():
        offenders = _unstated_inexact_dot_generals(jaxpr)
        assert not offenders, f"complex {name} for {shape} emitted unstated: {offenders}"


@pytest.mark.parametrize(
    ("shape", "seed"),
    [
        ((6, 4), 31),
        ((4, 4), 37),
        ((3, 6), 42),
        ((2, 5, 3), 43),
        ((2, 3, 5), 47),
    ],
)
def test_real_value_jvp_grad_and_hvp_match_float64_reference(
    shape: tuple[int, ...],
    seed: int,
) -> None:
    """Real values, JVP, grad, and HVP match ``float64`` ``jnp.linalg.qr`` within derived bounds."""
    m, n = shape[-2:]
    k = min(m, n)
    with jax.enable_x64(True):
        a32, a64 = _draw_f32_and_f64(shape, seed=seed)
        v32, v64 = _draw_f32_and_f64(shape, seed=seed + 100)
        wq32, wq64 = _draw_f32_and_f64((*shape[:-2], m, k), seed=seed + 200)
        wr32, wr64 = _draw_f32_and_f64((*shape[:-2], k, n), seed=seed + 300)

        ref_val = _ref_qr_tuple(a64)

        def _ref_jvp(x: jax.Array, t: jax.Array) -> tuple[jax.Array, jax.Array]:
            return jax.jvp(_ref_qr_tuple, (x,), (t,))[1]

        def _ref_grad(x: jax.Array) -> jax.Array:
            return jax.grad(lambda z: _real_scalar_loss(_ref_qr_tuple, z, wq64, wr64))(x)

        def _ref_hvp(x: jax.Array, t: jax.Array) -> jax.Array:
            return jax.jvp(_ref_grad, (x,), (t,))[1]

        ref_jvp = _ref_jvp(a64, v64)
        ref_grad = _ref_grad(a64)
        ref_hvp = _ref_hvp(a64, v64)

        kappa_val = mixed_condition_number(_ref_qr_tuple, a64)
        kappa_jvp = mixed_condition_number(_ref_jvp, a64, v64)
        kappa_grad = mixed_condition_number(_ref_grad, a64)
        kappa_hvp = mixed_condition_number(_ref_hvp, a64, v64)

        with jax.debug_nans(True), jax.debug_infs(True), jax.numpy_dtype_promotion("strict"):
            got_val64 = jax.jit(qr)(a64)
            got_jvp64 = jax.jit(lambda x, t: jax.jvp(qr, (x,), (t,))[1])(a64, v64)
            got_grad64 = jax.jit(jax.grad(lambda z: _real_scalar_loss(qr, z, wq64, wr64)))(a64)
            got_hvp64 = jax.jit(
                lambda x, t: jax.jvp(
                    jax.grad(lambda z: _real_scalar_loss(qr, z, wq64, wr64)), (x,), (t,)
                )[1]
            )(a64, v64)

        assert_forward_error(got_val64, ref_val, condition=kappa_val, what=f"f64 val {shape}")
        assert_forward_error(got_jvp64, ref_jvp, condition=kappa_jvp, what=f"f64 jvp {shape}")
        assert_forward_error(got_grad64, ref_grad, condition=kappa_grad, what=f"f64 grad {shape}")
        assert_forward_error(got_hvp64, ref_hvp, condition=kappa_hvp, what=f"f64 hvp {shape}")

    with jax.debug_nans(True), jax.debug_infs(True), jax.numpy_dtype_promotion("strict"):
        got_val32 = jax.jit(qr)(a32)
        got_jvp32 = jax.jit(lambda x, t: jax.jvp(qr, (x,), (t,))[1])(a32, v32)
        got_grad32 = jax.jit(jax.grad(jax.jit(lambda z: _real_scalar_loss(qr, z, wq32, wr32))))(a32)
        got_hvp32 = jax.jit(
            lambda x, t: jax.jvp(
                jax.grad(jax.jit(lambda z: _real_scalar_loss(qr, z, wq32, wr32))), (x,), (t,)
            )[1]
        )(a32, v32)

    assert_forward_error(got_val32, ref_val, condition=kappa_val, what=f"f32 val {shape}")
    assert_forward_error(got_jvp32, ref_jvp, condition=kappa_jvp, what=f"f32 jvp {shape}")
    assert_forward_error(got_grad32, ref_grad, condition=kappa_grad, what=f"f32 grad {shape}")
    assert_forward_error(got_hvp32, ref_hvp, condition=kappa_hvp, what=f"f32 hvp {shape}")


@pytest.mark.parametrize(
    ("shape", "seed"),
    [
        ((5, 3), 61),
        ((3, 3), 67),
        ((3, 5), 71),
        ((2, 4, 3), 73),
    ],
)
def test_complex_value_jvp_grad_and_hvp_match_complex128_reference(
    shape: tuple[int, ...],
    seed: int,
) -> None:
    """Complex values, JVP, grad, and HVP match ``complex128`` ``jnp.linalg.qr``."""
    m, n = shape[-2:]
    k = min(m, n)
    with jax.enable_x64(True):
        re32, re64 = _draw_f32_and_f64(shape, seed=seed)
        im32, im64 = _draw_f32_and_f64(shape, seed=seed + 10)
        vr32, vr64 = _draw_f32_and_f64(shape, seed=seed + 20)
        vi32, vi64 = _draw_f32_and_f64(shape, seed=seed + 30)
        wq32, wq64 = _draw_f32_and_f64((*shape[:-2], m, k), seed=seed + 40)
        wr32, wr64 = _draw_f32_and_f64((*shape[:-2], k, n), seed=seed + 50)

        def _ref_parts(
            re: jax.Array, im: jax.Array
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            q, r = jnp.linalg.qr(jax.lax.complex(re, im))
            return _split_complex_pair(q, r)

        def _ref_jvp(
            re: jax.Array, im: jax.Array, tr: jax.Array, ti: jax.Array
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            return jax.jvp(_ref_parts, (re, im), (tr, ti))[1]

        def _ref_grad(re: jax.Array, im: jax.Array) -> tuple[jax.Array, jax.Array]:
            g = jax.grad(
                lambda r, i: _complex_scalar_loss(jnp.linalg.qr, r, i, wq64, wr64),
                argnums=(0, 1),
            )(re, im)
            return g[0], g[1]

        def _ref_hvp(
            re: jax.Array, im: jax.Array, tr: jax.Array, ti: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            return jax.jvp(_ref_grad, (re, im), (tr, ti))[1]

        ref_val = _ref_parts(re64, im64)
        ref_jvp = _ref_jvp(re64, im64, vr64, vi64)
        ref_grad = _ref_grad(re64, im64)
        ref_hvp = _ref_hvp(re64, im64, vr64, vi64)

        kappa_val = mixed_condition_number(_ref_parts, re64, im64)
        kappa_jvp = mixed_condition_number(_ref_jvp, re64, im64, vr64, vi64)
        kappa_grad = mixed_condition_number(_ref_grad, re64, im64)
        kappa_hvp = mixed_condition_number(_ref_hvp, re64, im64, vr64, vi64)

        with jax.debug_nans(True), jax.debug_infs(True), jax.numpy_dtype_promotion("strict"):
            got_val64 = jax.jit(lambda r, i: _split_complex_pair(*qr(jax.lax.complex(r, i))))(
                re64, im64
            )
            got_grad64 = jax.jit(
                jax.grad(
                    lambda r, i: _complex_scalar_loss(qr, r, i, wq64, wr64),
                    argnums=(0, 1),
                )
            )(re64, im64)

        assert_forward_error(got_val64, ref_val, condition=kappa_val, what=f"c128 val {shape}")
        assert_forward_error(got_grad64, ref_grad, condition=kappa_grad, what=f"c128 grad {shape}")

    def _qr_parts(
        re: jax.Array, im: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        return _split_complex_pair(*qr(jax.lax.complex(re, im)))

    grad32_fn = jax.grad(
        jax.jit(lambda r, i: _complex_scalar_loss(qr, r, i, wq32, wr32)),
        argnums=(0, 1),
    )
    with jax.debug_nans(True), jax.debug_infs(True), jax.numpy_dtype_promotion("strict"):
        got_val32 = jax.jit(_qr_parts)(re32, im32)
        got_jvp32 = jax.jit(lambda r, i, tr, ti: jax.jvp(_qr_parts, (r, i), (tr, ti))[1])(
            re32, im32, vr32, vi32
        )
        got_grad32 = jax.jit(grad32_fn)(re32, im32)
        got_hvp32 = jax.jit(lambda r, i, tr, ti: jax.jvp(grad32_fn, (r, i), (tr, ti))[1])(
            re32, im32, vr32, vi32
        )

    assert_forward_error(got_val32, ref_val, condition=kappa_val, what=f"c64 val {shape}")
    assert_forward_error(got_jvp32, ref_jvp, condition=kappa_jvp, what=f"c64 jvp {shape}")
    assert_forward_error(got_grad32, ref_grad, condition=kappa_grad, what=f"c64 grad {shape}")
    assert_forward_error(got_hvp32, ref_hvp, condition=kappa_hvp, what=f"c64 hvp {shape}")


@pytest.mark.parametrize("shape", [(3, 5, 3), (3, 3, 5)])
def test_vmap_and_vmap_grad_match_float64_reference(shape: tuple[int, ...]) -> None:
    """``jax.vmap`` and ``jax.vmap(jax.grad(...))`` match ``float64`` reference."""
    m, n = shape[-2:]
    k = min(m, n)
    with jax.enable_x64(True):
        a32, a64 = _draw_f32_and_f64(shape, seed=81)
        wq32, wq64 = _draw_f32_and_f64((m, k), seed=83)
        wr32, wr64 = _draw_f32_and_f64((k, n), seed=89)

        ref_val = _ref_qr_tuple(a64)
        kappa_val = mixed_condition_number(_ref_qr_tuple, a64)

        def _ref_batch_grad(x: jax.Array) -> jax.Array:
            return jax.vmap(jax.grad(lambda z: _real_scalar_loss(jnp.linalg.qr, z, wq64, wr64)))(x)

        ref_grad = _ref_batch_grad(a64)
        kappa_grad = mixed_condition_number(_ref_batch_grad, a64)

    with jax.debug_nans(True), jax.debug_infs(True), jax.numpy_dtype_promotion("strict"):
        got_val = jax.jit(jax.vmap(qr))(a32)
        got_grad = jax.jit(jax.vmap(jax.grad(lambda z: _real_scalar_loss(qr, z, wq32, wr32))))(a32)

    assert_forward_error(got_val, ref_val, condition=kappa_val, what=f"vmap val {shape}")
    assert_forward_error(got_grad, ref_grad, condition=kappa_grad, what=f"vmap grad {shape}")


def test_empty_promotion_and_input_validation() -> None:
    """Empty dimensions, dtype promotion, and rank validation work as documented."""
    for shape in ((0, 0), (3, 0), (0, 4)):
        empty = jnp.zeros(shape, dtype=jnp.float32)
        m, n = shape
        k = min(m, n)
        with jax.debug_nans(True), jax.debug_infs(True), jax.numpy_dtype_promotion("strict"):
            q, r = jax.jit(qr)(empty)
            g = jax.jit(jax.grad(lambda z: jnp.sum(qr(z)[0]) + jnp.sum(qr(z)[1])))(empty)
        assert q.shape == (m, k)
        assert r.shape == (k, n)
        assert g.shape == shape

    base = np.array([[1, 2], [3, 4]], dtype=np.float64)
    q_ref, r_ref = np.linalg.qr(base)
    for dtype in (jnp.int32, jnp.float16, jnp.bfloat16):
        arr = jnp.asarray(base, dtype=dtype)
        with jax.numpy_dtype_promotion("strict"):
            q, r = jax.jit(qr)(arr)
        assert q.dtype == jnp.float32
        assert r.dtype == jnp.float32
        assert_forward_error((q, r), (q_ref, r_ref), condition=20.0, what=f"qr promote {dtype}")

    for bad in (jnp.asarray(1.0, dtype=jnp.float32), jnp.ones((4,), dtype=jnp.float32)):
        with pytest.raises(ValueError, match="at least 2 dimensions"):
            qr(bad)
