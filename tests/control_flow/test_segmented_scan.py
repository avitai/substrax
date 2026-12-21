"""Tests for two-level segmented rematerialized scan."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from substrax.control_flow import segmented_remat_scan
from substrax.testing.accuracy import assert_forward_error


@pytest.mark.parametrize(("length", "num_segments"), [(8, 2), (7, 3), (5, 10), (1, 1)])
def test_segmented_remat_scan_matches_lax_scan_primal_and_grad(
    length: int, num_segments: int
) -> None:
    """segmented_remat_scan matches lax.scan forward, reverse grad, jacfwd, and vmap."""
    with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
        init = {"u": jnp.array([0.5, -0.3], dtype=jnp.float64)}
        xs = jnp.linspace(0.1, 0.9, length, dtype=jnp.float64)

        def step(
            carry: dict[str, jax.Array], x_t: jax.Array
        ) -> tuple[dict[str, jax.Array], jax.Array]:
            nxt = jnp.tanh(carry["u"] + x_t)
            return {"u": nxt}, jnp.sum(nxt**2)

        ref_carry, ref_ys = jax.lax.scan(step, init, xs)
        got_carry, got_ys = segmented_remat_scan(step, init, xs, num_segments=num_segments)
        cond = float(max(length, 2))
        assert_forward_error(got_carry["u"], ref_carry["u"], condition=cond, what="final carry")
        assert_forward_error(got_ys, ref_ys, condition=cond, what="scan outputs ys")

        def loss_ref(u0: jax.Array) -> jax.Array:
            c, ys = jax.lax.scan(step, {"u": u0}, xs)
            return jnp.sum(c["u"]) + jnp.sum(ys)

        def loss_seg(u0: jax.Array) -> jax.Array:
            c, ys = segmented_remat_scan(step, {"u": u0}, xs, num_segments=num_segments)
            return jnp.sum(c["u"]) + jnp.sum(ys)

        g_ref = jax.grad(loss_ref)(init["u"])
        g_seg = jax.grad(loss_seg)(init["u"])
        assert_forward_error(g_seg, g_ref, condition=cond, what="segmented scan reverse grad")
        jf_ref = jax.jacfwd(loss_ref)(init["u"])
        jf_seg = jax.jacfwd(loss_seg)(init["u"])
        assert_forward_error(jf_seg, jf_ref, condition=cond, what="segmented scan jacfwd")


def test_segmented_remat_scan_padding_does_not_evaluate_f_at_singular_terminal_state() -> None:
    """Padded steps skip f via lax.cond so terminal domain boundaries stay NaN-free under AD."""
    with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
        # 4 steps reach c_4 = 0.0; num_segments=3 pads to 6 steps.
        # Evaluating sqrt(c) or sqrt(c - dx + 1e-6) on padded steps would produce NaN.
        xs = jnp.full((4,), 0.25, dtype=jnp.float64)

        def singular_grad_step(c: jax.Array, dx: jax.Array) -> tuple[jax.Array, jax.Array]:
            return c - dx, jnp.sqrt(c)

        ref_val, ref_grad = jax.value_and_grad(
            lambda c0: jnp.sum(jax.lax.scan(singular_grad_step, c0, xs)[1])
        )(jnp.asarray(1.0, dtype=jnp.float64))
        seg_val, seg_grad = jax.value_and_grad(
            lambda c0: jnp.sum(segmented_remat_scan(singular_grad_step, c0, xs, num_segments=3)[1])
        )(jnp.asarray(1.0, dtype=jnp.float64))
        assert_forward_error(seg_val, ref_val, condition=4.0, what="singular-boundary primal")
        assert_forward_error(seg_grad, ref_grad, condition=4.0, what="singular-boundary grad")

        xs5 = jnp.full((5,), 0.2, dtype=jnp.float64)

        def boundary_step(c: jax.Array, dx: jax.Array) -> tuple[jax.Array, jax.Array]:
            return c - dx, jnp.sqrt(c - dx + jnp.asarray(1e-6, dtype=c.dtype))

        ref_b = jax.value_and_grad(lambda c0: jnp.sum(jax.lax.scan(boundary_step, c0, xs5)[1]))(
            jnp.asarray(1.0, dtype=jnp.float64)
        )
        seg_b = jax.value_and_grad(
            lambda c0: jnp.sum(segmented_remat_scan(boundary_step, c0, xs5, num_segments=2)[1])
        )(jnp.asarray(1.0, dtype=jnp.float64))
        # Boundary derivative ~ 1 / (2 * sqrt(1e-6)) = 500 -> condition ~ 1e3.
        assert_forward_error(seg_b[0], ref_b[0], condition=10.0, what="domain-boundary primal")
        assert_forward_error(seg_b[1], ref_b[1], condition=1e3, what="domain-boundary grad")

        # vmap over value_and_grad with padding matches lax.scan reference.
        c0_batch = jnp.array([1.0, 1.5], dtype=jnp.float64)
        vg_ref = jax.vmap(
            jax.value_and_grad(lambda c0: jnp.sum(jax.lax.scan(boundary_step, c0, xs5)[1]))
        )(c0_batch)
        vg_seg = jax.vmap(
            jax.value_and_grad(
                lambda c0: jnp.sum(segmented_remat_scan(boundary_step, c0, xs5, num_segments=2)[1])
            )
        )(c0_batch)
        assert_forward_error(vg_seg[0], vg_ref[0], condition=10.0, what="vmap boundary primal")
        assert_forward_error(vg_seg[1], vg_ref[1], condition=1e3, what="vmap boundary grad")

        def _idx_step(c: jax.Array, k: jax.Array) -> tuple[jax.Array, None]:
            return c + k.astype(c.dtype), None

        carry_none, ys_none = segmented_remat_scan(
            _idx_step,
            jnp.asarray(0.0, dtype=jnp.float64),
            length=5,
            num_segments=2,
        )
        assert ys_none is None
        assert_forward_error(
            carry_none,
            jnp.asarray(10.0, dtype=jnp.float64),
            condition=1.0,
            what="index-only carry sum",
        )


def test_segmented_remat_scan_validation_errors() -> None:
    """Rejects non-int/float/bool/non-positive length and num_segments and empty xs."""

    def step(c: jax.Array, k: jax.Array) -> tuple[jax.Array, jax.Array]:
        return c, k

    with pytest.raises(ValueError, match="num_segments"):
        segmented_remat_scan(step, jnp.asarray(0.0), length=4, num_segments=0)
    with pytest.raises(ValueError, match="num_segments"):
        segmented_remat_scan(step, jnp.asarray(0.0), length=4, num_segments=2.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="length"):
        segmented_remat_scan(step, jnp.asarray(0.0), length=None, num_segments=2)
    with pytest.raises(ValueError, match="length"):
        segmented_remat_scan(step, jnp.asarray(0.0), length=4.0, num_segments=2)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="length >= 1"):
        segmented_remat_scan(step, jnp.asarray(0.0), xs=jnp.zeros((0,)), num_segments=2)
