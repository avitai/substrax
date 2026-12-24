"""Tests for backend-aware division rounding bounds in ``substrax.testing.accuracy``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from substrax.testing.accuracy import division_roundoff, unit_roundoff


def test_division_roundoff_contracts_and_backend_validation() -> None:
    """``division_roundoff`` models IEEE-754 on CPU and PTX ``div.full.f32`` (4 u) on CUDA."""
    u16 = unit_roundoff(jnp.float16)
    ubf16 = unit_roundoff(jnp.bfloat16)
    u32 = unit_roundoff(jnp.float32)
    u64 = unit_roundoff(jnp.float64)

    assert division_roundoff(jnp.float16, backend="cpu") == u16
    assert division_roundoff(jnp.bfloat16, backend="cpu") == ubf16
    assert division_roundoff(jnp.float32, backend="cpu") == u32
    assert division_roundoff(jnp.float64, backend="cpu") == u64

    assert division_roundoff(jnp.float16, backend="cuda") == u16
    assert division_roundoff(jnp.bfloat16, backend="cuda") == ubf16
    assert division_roundoff(jnp.float32, backend="cuda") == 4.0 * u32
    assert division_roundoff(jnp.float64, backend="cuda") == u64

    for unsupported in ("gpu", "rocm", "tpu", "metal"):
        with pytest.raises(ValueError, match="verified"):
            division_roundoff(jnp.float32, backend=unsupported)

    for invalid_dtype in (jnp.int32, jnp.complex64, jnp.complex128):
        with pytest.raises(TypeError, match="real floating-point"):
            division_roundoff(invalid_dtype, backend="cpu")
        with pytest.raises(TypeError, match="real floating-point"):
            division_roundoff(invalid_dtype, backend="cuda")


def test_division_roundoff_auto_detection_distinguishes_cuda_rocm_and_tpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default backend detection resolves CUDA via client platform_version and rejects ROCm/TPU."""

    class _FakeClient:
        def __init__(self, platform_version: str) -> None:
            self.platform_version = platform_version

    class _FakeDevice:
        def __init__(self, platform: str, platform_version: str) -> None:
            self.platform = platform
            self.client = _FakeClient(platform_version)

    u32 = unit_roundoff(jnp.float32)

    monkeypatch.setattr(jax, "devices", lambda: [_FakeDevice("gpu", "PJRT C API\ncuda 12090")])
    assert division_roundoff(jnp.float32) == 4.0 * u32
    assert division_roundoff(jnp.float64) == unit_roundoff(jnp.float64)

    monkeypatch.setattr(jax, "devices", lambda: [_FakeDevice("gpu", "PJRT C API\nrocm 60200")])
    with pytest.raises(ValueError, match="verified"):
        division_roundoff(jnp.float32)

    monkeypatch.setattr(jax, "devices", lambda: [_FakeDevice("tpu", "PJRT C API\ntpu")])
    with pytest.raises(ValueError, match="verified"):
        division_roundoff(jnp.float32)


def test_division_roundoff_holds_over_random_normal_bit_patterns() -> None:
    """Random normal pairs across the full exponent range stay within ``division_roundoff``.

    CI runs on CPU, where division is IEEE-754 correctly rounded; the CUDA ``div.full.f32``
    claim is exercised only when this test runs on a CUDA GPU host.
    """
    rng = np.random.default_rng(172)
    div = jax.jit(lambda a, b: a / b)
    n_pairs = 2_000_000 if jax.default_backend() == "gpu" else 200_000

    raw_a = rng.integers(0x00800000, 0x7F800000, size=n_pairs, dtype=np.uint32)
    raw_b = rng.integers(0x00800000, 0x7F800000, size=n_pairs, dtype=np.uint32)
    signs_a = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=n_pairs)
    signs_b = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=n_pairs)
    a32 = raw_a.view(np.float32) * signs_a
    b32 = raw_b.view(np.float32) * signs_b
    q64 = a32.astype(np.float64) / b32.astype(np.float64)
    f32_info = np.finfo(np.float32)
    keep = np.isfinite(q64) & (np.abs(q64) >= f32_info.tiny) & (np.abs(q64) <= f32_info.max)
    a32, b32, q64 = a32[keep], b32[keep], q64[keep]

    got32 = np.asarray(div(jnp.asarray(a32), jnp.asarray(b32)), dtype=np.float64)
    rel_err_32 = float(np.max(np.abs(got32 - q64) / np.abs(q64)))
    assert rel_err_32 <= division_roundoff(jnp.float32)

    for narrow in (jnp.float16, jnp.bfloat16):
        a_n = jnp.asarray(rng.uniform(1e-2, 1e2, size=n_pairs).astype(np.float32)).astype(narrow)
        b_n = jnp.asarray(rng.uniform(1e-2, 1e2, size=n_pairs).astype(np.float32)).astype(narrow)
        got_n = np.asarray(div(a_n, b_n).astype(jnp.float32), dtype=np.float64)
        ref_n = np.asarray(a_n.astype(jnp.float32), dtype=np.float64) / np.asarray(
            b_n.astype(jnp.float32), dtype=np.float64
        )
        rel_err_n = float(np.max(np.abs(got_n - ref_n) / np.abs(ref_n)))
        assert rel_err_n <= division_roundoff(narrow)

    with jax.enable_x64(True):
        a64 = rng.uniform(1e-6, 1e6, size=100_000) * rng.choice([-1.0, 1.0], size=100_000)
        b64 = rng.uniform(1e-6, 1e6, size=100_000) * rng.choice([-1.0, 1.0], size=100_000)
        got64 = np.asarray(div(jnp.asarray(a64), jnp.asarray(b64)), dtype=np.float64)
        ref64 = a64 / b64
        rel_err_64 = float(np.max(np.abs(got64 - ref64) / np.abs(ref64)))
        assert rel_err_64 <= division_roundoff(jnp.float64)


def test_division_roundoff_float16_critical_significand_pairs_and_bf16_gap() -> None:
    """All 292 critical float16 significand pairs across normal exponents stay within ``u16``.

    CI runs on CPU, where division is IEEE-754 correctly rounded; the CUDA ``div.full.f32``
    rounding claim for the 292 critical ``float16`` pairs is checked only on a CUDA GPU host.
    """
    u32_4 = 4.0 * unit_roundoff(jnp.float32)

    # bfloat16 (p = 8): verify 0 of all 16,384 significand pairs lie within 4 * u32 = 2^-22
    # of a bfloat16 rounding midpoint, proving cvt.rn.bf16.f32(div.full.f32(...)) <= u_bf16.
    sig_bf16 = np.arange(128, 256, dtype=np.float64)
    q_bf16 = sig_bf16[:, None] / sig_bf16[None, :]
    s_bf16 = q_bf16 / (2.0 ** np.floor(np.log2(q_bf16))) * 128.0
    rel_bf16 = np.abs(s_bf16 - (np.floor(s_bf16) + 0.5)) / s_bf16
    assert int(np.sum(rel_bf16 < u32_4)) == 0

    # float16 (p = 11): enumerate all 292 significand pairs within 4 * u32 of a midpoint and
    # evaluate every normal exponent pair whose exact quotient lies in normal float16 range.
    sig_f16 = np.arange(1024, 2048, dtype=np.float64)
    q_f16 = sig_f16[:, None] / sig_f16[None, :]
    s_f16 = q_f16 / (2.0 ** np.floor(np.log2(q_f16))) * 1024.0
    rel_f16 = np.abs(s_f16 - (np.floor(s_f16) + 0.5)) / s_f16
    ia, ib = np.nonzero(rel_f16 < u32_4)
    assert len(ia) == 292

    m_a = sig_f16[ia] / 1024.0
    m_b = sig_f16[ib] / 1024.0
    exps = np.arange(-14, 16, dtype=np.int32)
    ea_grid, eb_grid = np.meshgrid(exps, exps, indexing="ij")
    a64 = m_a[:, None] * (2.0 ** ea_grid.ravel()[None, :])
    b64 = m_b[:, None] * (2.0 ** eb_grid.ravel()[None, :])
    q_exact = a64 / b64
    f16_info = np.finfo(np.float16)
    keep = (q_exact >= float(f16_info.tiny)) & (q_exact <= float(f16_info.max))
    a_f16 = a64[keep].astype(np.float16)
    b_f16 = b64[keep].astype(np.float16)
    q_ref = a_f16.astype(np.float64) / b_f16.astype(np.float64)

    div = jax.jit(lambda x, y: x / y)
    got_f16 = np.asarray(div(jnp.asarray(a_f16), jnp.asarray(b_f16)), dtype=np.float64)
    max_rel = float(np.max(np.abs(got_f16 - q_ref) / np.abs(q_ref)))
    assert max_rel <= division_roundoff(jnp.float16)
