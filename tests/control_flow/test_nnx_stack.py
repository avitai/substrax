"""Tests for homogeneous Flax NNX layer stack creation and scanned execution."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Hashable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from substrax.control_flow import create_nnx_stack, RematConfig, scan_nnx_stack
from substrax.runtime import JaxRuntime
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number
from substrax.testing.child_process import child_environment
from substrax.testing.compiles import expect_compiles


class _AffineBlock(nnx.Module):
    """Minimal affine residual block for testing homogeneous NNX layer stacks."""

    def __init__(self, dim: int, *, dtype: jnp.dtype, rngs: nnx.Rngs) -> None:
        self.linear = nnx.Linear(dim, dim, param_dtype=dtype, rngs=rngs)

    def __call__(self, x: jax.Array, scale: jax.Array) -> jax.Array:
        return x + scale * jnp.tanh(self.linear(x))


class _DropoutBlock(nnx.Module):
    """Residual block with dropout to verify ``nnx.view`` mode switching."""

    def __init__(self, dim: int, *, rngs: nnx.Rngs) -> None:
        self.linear = nnx.Linear(dim, dim, rngs=rngs)
        self.dropout = nnx.Dropout(rate=0.5)

    def __call__(self, x: jax.Array) -> jax.Array:
        return x + self.dropout(self.linear(x))


class _StatelessScaleBlock(nnx.Module):
    """Parameterless block to verify explicit ``length`` scanning."""

    def __init__(self, factor: float) -> None:
        self.factor = factor

    def __call__(self, x: jax.Array) -> jax.Array:
        return x * jnp.asarray(self.factor, dtype=x.dtype)


def _affine_step(
    block: _AffineBlock,
    carry: jax.Array,
    step_x: jax.Array | None,
    const_args: jax.Array | None,
    static_args: tuple[Hashable, ...],
) -> tuple[jax.Array, jax.Array]:
    """Module-level scan step for ``_AffineBlock``."""
    scale = jnp.ones((), dtype=carry.dtype) if step_x is None else step_x
    bias = jnp.zeros((), dtype=carry.dtype) if const_args is None else const_args
    gain = float(static_args[0]) if static_args else 1.0  # type: ignore[arg-type]
    nxt = block(carry, scale) * jnp.asarray(gain, dtype=carry.dtype) + bias
    return nxt, jnp.sum(nxt)


def _affine_carry_only_step(
    block: _AffineBlock,
    carry: jax.Array,
    step_x: jax.Array | None,
    const_args: jax.Array | None,
    static_args: tuple[Hashable, ...],
) -> tuple[jax.Array, None]:
    """Carry-only scan step returning ``None`` per-layer outputs."""
    nxt, _ = _affine_step(block, carry, step_x, const_args, static_args)
    return nxt, None


def _dropout_step(
    block: _DropoutBlock,
    carry: jax.Array,
    step_x: None,
    const_args: None,
    static_args: tuple[Hashable, ...],
) -> tuple[jax.Array, None]:
    """Scan step for ``_DropoutBlock``."""
    del step_x, const_args, static_args
    return block(carry), None


class _BatchNormBlock(nnx.Module):
    """Block combining ``nnx.Param``, ``nnx.BatchStat``, and non-Param ``nnx.Variable``."""

    def __init__(self, dim: int, *, dtype: jnp.dtype, rngs: nnx.Rngs) -> None:
        self.linear = nnx.Linear(dim, dim, param_dtype=dtype, rngs=rngs)
        self.bn = nnx.BatchNorm(
            dim, use_running_average=True, dtype=dtype, param_dtype=dtype, rngs=rngs
        )
        self.gain = nnx.Variable(jnp.asarray(0.5, dtype=dtype))

    def __call__(self, x: jax.Array) -> jax.Array:
        return x + self.gain[...] * self.bn(self.linear(x))


class _StochasticBlock(nnx.Module):
    """Residual block consuming an explicit per-layer PRNG key from ``xs``."""

    def __init__(self, dim: int, *, rngs: nnx.Rngs) -> None:
        self.linear = nnx.Linear(dim, dim, rngs=rngs)

    def __call__(self, x: jax.Array, key: jax.Array) -> jax.Array:
        noise = jax.random.normal(key, x.shape, dtype=x.dtype) * jnp.asarray(0.1, dtype=x.dtype)
        return x + self.linear(x) + noise


def _bn_step(
    block: _BatchNormBlock,
    carry: jax.Array,
    step_x: None,
    const_args: None,
    static_args: tuple[Hashable, ...],
) -> tuple[jax.Array, None]:
    """Scan step for ``_BatchNormBlock``."""
    del step_x, const_args, static_args
    return block(carry), None


def _stochastic_step(
    block: _StochasticBlock,
    carry: jax.Array,
    step_key: jax.Array,
    const_args: None,
    static_args: tuple[Hashable, ...],
) -> tuple[jax.Array, jax.Array]:
    """Scan step consuming a per-layer PRNG key from ``xs``."""
    del const_args, static_args
    nxt = block(carry, step_key)
    return nxt, nxt


def _pytree_carry_step(
    block: _AffineBlock,
    carry: tuple[jax.Array, jax.Array],
    step_x: jax.Array,
    const_args: None,
    static_args: tuple[Hashable, ...],
) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
    """Scan step carrying a tuple ``(s, z)`` of coupled arrays."""
    del const_args, static_args
    s, z = carry
    s_next = block(s, step_x)
    z_next = z + jnp.asarray(0.25, dtype=z.dtype) * s_next
    return (s_next, z_next), jnp.sum(z_next)


def _stateless_step(
    block: _StatelessScaleBlock,
    carry: jax.Array,
    step_x: None,
    const_args: None,
    static_args: tuple[Hashable, ...],
) -> tuple[jax.Array, jax.Array]:
    """Scan step for ``_StatelessScaleBlock``."""
    del step_x, const_args, static_args
    nxt = block(carry)
    return nxt, nxt


def _unrolled_affine(
    stack: _AffineBlock,
    x0: jax.Array,
    scales: jax.Array | None,
    bias: jax.Array | None,
    gain: float,
) -> tuple[jax.Array, jax.Array]:
    """Reference manual layer-by-layer evaluation for exact primal/gradient parity."""
    graphdef, state = nnx.split(stack)
    count = int(jax.tree.leaves(state)[0].shape[0])
    carry = x0
    ys: list[jax.Array] = []
    for idx in range(count):
        layer_state = jax.tree.map(lambda leaf, i=idx: leaf[i], state)
        block = nnx.merge(graphdef, layer_state, copy=True)
        sc = None if scales is None else scales[idx]
        carry, y = _affine_step(block, carry, sc, bias, (gain,))
        ys.append(y)
    return carry, jnp.stack(ys, axis=0)


class TestCreateNnxStack:
    """Tests for :func:`substrax.control_flow.create_nnx_stack`."""

    @pytest.mark.parametrize("graph_mode", [True, False])
    @pytest.mark.parametrize("count", [1, 4])
    def test_builds_independent_layers_in_both_modes(self, graph_mode: bool, count: int) -> None:
        """Builds a vectorized stack with leading axis ``count`` and distinct per-layer weights."""
        with nnx.set_graph_mode(graph_mode):
            stack = create_nnx_stack(
                lambda r: _AffineBlock(3, dtype=jnp.dtype(jnp.float32), rngs=r),
                count,
                rngs=nnx.Rngs(7),
            )
            kernel = stack.linear.kernel[...]
            assert kernel.shape == (count, 3, 3)
            if count > 1:
                assert not bool(jnp.allclose(kernel[0], kernel[1]))

    def test_repeated_calls_advance_rngs_to_distinct_stacks(self) -> None:
        """Consecutive ``create_nnx_stack`` calls sharing one ``nnx.Rngs`` differ."""
        rngs = nnx.Rngs(123)
        stack_a = create_nnx_stack(
            lambda r: _AffineBlock(3, dtype=jnp.dtype(jnp.float32), rngs=r),
            3,
            rngs=rngs,
        )
        stack_b = create_nnx_stack(
            lambda r: _AffineBlock(3, dtype=jnp.dtype(jnp.float32), rngs=r),
            3,
            rngs=rngs,
        )
        assert not bool(jnp.allclose(stack_a.linear.kernel[...], stack_b.linear.kernel[...]))

    def test_invalid_count_raises_type_or_value_error(self) -> None:
        """Rejects non-positive counts with ``ValueError`` and bool/non-int with ``TypeError``."""
        for bad_val in (0, -2):
            with pytest.raises(ValueError, match="count"):
                create_nnx_stack(
                    lambda r: _AffineBlock(2, dtype=jnp.dtype(jnp.float32), rngs=r),
                    bad_val,
                    rngs=nnx.Rngs(0),
                )
        for bad_type in (True, 2.5):
            with pytest.raises(TypeError, match="count"):
                create_nnx_stack(
                    lambda r: _AffineBlock(2, dtype=jnp.dtype(jnp.float32), rngs=r),
                    bad_type,  # type: ignore[arg-type]
                    rngs=nnx.Rngs(0),
                )


class TestScanNnxStack:
    """Tests for :func:`substrax.control_flow.scan_nnx_stack`."""

    @pytest.mark.parametrize("graph_mode", [True, False])
    def test_matches_unrolled_primal_grad_jacfwd_and_vmap(self, graph_mode: bool) -> None:
        """Matches unrolled forward, reverse grad, jacfwd, and vmap under strict + debug_nans."""
        with (
            jax.enable_x64(True),
            jax.numpy_dtype_promotion("strict"),
            jax.debug_nans(True),
            nnx.set_graph_mode(graph_mode),
        ):
            stack = create_nnx_stack(
                lambda r: _AffineBlock(3, dtype=jnp.dtype(jnp.float64), rngs=r),
                4,
                rngs=nnx.Rngs(11),
            )
            x0 = jnp.array([[0.3, -0.4, 0.7], [-0.2, 0.5, -0.6]], dtype=jnp.float64)
            scales = jnp.array([0.5, 0.75, 1.0, 0.25], dtype=jnp.float64)
            bias = jnp.array([[0.1, -0.05, 0.02]], dtype=jnp.float64)
            gain = 0.9

            ref_carry, ref_ys = _unrolled_affine(stack, x0, scales, bias, gain)
            got_carry, got_ys = scan_nnx_stack(
                stack,
                x0,
                _affine_step,
                xs=scales,
                const_args=bias,
                static_args=(gain,),
            )
            gd, st = nnx.split(stack)
            cond_fwd: Any = mixed_condition_number(
                lambda s_in, x_in, sc_in, b_in: _unrolled_affine(
                    nnx.merge(gd, s_in, copy=True), x_in, sc_in, b_in, gain
                ),
                st,
                x0,
                scales,
                bias,
            )
            cond_carry, cond_ys = cond_fwd
            assert_forward_error(got_carry, ref_carry, condition=cond_carry, what="final carry")
            assert_forward_error(got_ys, ref_ys, condition=cond_ys, what="per-layer outputs")

            # Carry-only mode (ys is None) and xs=None.
            carry_only, ys_none = scan_nnx_stack(
                stack,
                x0,
                _affine_carry_only_step,
                const_args=bias,
                static_args=(gain,),
            )
            assert ys_none is None
            ref_no_xs, _ = _unrolled_affine(stack, x0, None, bias, gain)
            cond_no_xs = mixed_condition_number(
                lambda s_in, x_in, b_in: _unrolled_affine(
                    nnx.merge(gd, s_in, copy=True), x_in, None, b_in, gain
                )[0],
                st,
                x0,
                bias,
            )
            assert_forward_error(
                carry_only, ref_no_xs, condition=cond_no_xs, what="carry-only xs=None"
            )

            # Reverse-mode nnx.grad (wrt parameters) and jax.grad / jacfwd (wrt input).
            def loss_ref(mod: _AffineBlock, x_in: jax.Array) -> jax.Array:
                c, ys = _unrolled_affine(mod, x_in, scales, bias, gain)
                return jnp.sum(c**2) + jnp.sum(ys)

            def loss_scan(mod: _AffineBlock, x_in: jax.Array) -> jax.Array:
                c, ys = scan_nnx_stack(
                    mod, x_in, _affine_step, xs=scales, const_args=bias, static_args=(gain,)
                )
                return jnp.sum(c**2) + jnp.sum(ys)

            g_mod_ref, g_x_ref = nnx.grad(loss_ref, argnums=(0, 1))(stack, x0)
            g_mod_got, g_x_got = nnx.grad(loss_scan, argnums=(0, 1))(stack, x0)
            cond_grads: Any = mixed_condition_number(
                jax.grad(
                    lambda s_arg, x_arg: loss_ref(nnx.merge(gd, s_arg, copy=True), x_arg),
                    argnums=(0, 1),
                ),
                st,
                x0,
            )
            cond_g_st, cond_g_x = cond_grads
            assert_forward_error(g_x_got, g_x_ref, condition=cond_g_x, what="grad wrt x0")
            for got_leaf, ref_leaf, cond_leaf in zip(
                jax.tree.leaves(g_mod_got),
                jax.tree.leaves(g_mod_ref),
                jax.tree.leaves(cond_g_st),
                strict=True,
            ):
                assert_forward_error(
                    got_leaf, ref_leaf, condition=float(cond_leaf), what="grad wrt params"
                )

            jf_ref = jax.jacfwd(lambda x_in: loss_ref(stack, x_in))(x0)
            jf_got = jax.jacfwd(lambda x_in: loss_scan(stack, x_in))(x0)
            assert_forward_error(jf_got, jf_ref, condition=cond_g_x, what="jacfwd wrt x0")

            # vmap over batch inputs.
            x_batch = jnp.stack([x0, x0 * jnp.asarray(-0.5, dtype=jnp.float64)], axis=0)
            vm_ref, _ = jax.vmap(lambda xb: _unrolled_affine(stack, xb, scales, bias, gain))(
                x_batch
            )
            vm_got, _ = jax.vmap(
                lambda xb: scan_nnx_stack(
                    stack, xb, _affine_step, xs=scales, const_args=bias, static_args=(gain,)
                )
            )(x_batch)
            cond_vm = mixed_condition_number(
                lambda s_in, xb_in: jax.vmap(
                    lambda xb: _unrolled_affine(
                        nnx.merge(gd, s_in, copy=True), xb, scales, bias, gain
                    )[0]
                )(xb_in),
                st,
                x_batch,
            )
            assert_forward_error(vm_got, vm_ref, condition=cond_vm, what="vmap carry")

    def test_remat_config_matches_uncheckpointed_scan(self) -> None:
        """RematConfig (with checkpoint_name_tag) matches uncheckpointed forward and nnx.grad."""
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            stack = create_nnx_stack(
                lambda r: _AffineBlock(3, dtype=jnp.dtype(jnp.float64), rngs=r),
                4,
                rngs=nnx.Rngs(19),
            )
            x0 = jnp.array([[0.2, -0.3, 0.5]], dtype=jnp.float64)
            scales = jnp.array([0.4, 0.6, 0.8, 1.0], dtype=jnp.float64)

            def loss_lax(mod: _AffineBlock, x_in: jax.Array) -> jax.Array:
                c, ys = scan_nnx_stack(mod, x_in, _affine_step, xs=scales)
                return jnp.sum(c**2) + jnp.sum(ys)

            remat_cfg = RematConfig(
                policy=jax.checkpoint_policies.nothing_saveable,
                checkpoint_name_tag="layer_carry",
                prevent_cse=False,
            )

            def loss_remat(mod: _AffineBlock, x_in: jax.Array) -> jax.Array:
                c, ys = scan_nnx_stack(mod, x_in, _affine_step, xs=scales, remat=remat_cfg)
                return jnp.sum(c**2) + jnp.sum(ys)

            gd, st = nnx.split(stack)
            cond_val = mixed_condition_number(
                lambda s_in, x_in: loss_lax(nnx.merge(gd, s_in, copy=True), x_in),
                st,
                x0,
            )
            cond_remat_grads: Any = mixed_condition_number(
                jax.grad(
                    lambda s_arg, x_arg: loss_lax(nnx.merge(gd, s_arg, copy=True), x_arg),
                    argnums=(0, 1),
                ),
                st,
                x0,
            )
            cond_g_st, cond_g_x = cond_remat_grads

            val_ref, (g_mod_ref, g_x_ref) = nnx.value_and_grad(loss_lax, argnums=(0, 1))(stack, x0)
            val_remat, (g_mod_remat, g_x_remat) = nnx.value_and_grad(loss_remat, argnums=(0, 1))(
                stack, x0
            )
            assert_forward_error(val_remat, val_ref, condition=cond_val, what="remat primal")
            assert_forward_error(g_x_remat, g_x_ref, condition=cond_g_x, what="remat grad x0")
            for got_leaf, ref_leaf, cond_leaf in zip(
                jax.tree.leaves(g_mod_remat),
                jax.tree.leaves(g_mod_ref),
                jax.tree.leaves(cond_g_st),
                strict=True,
            ):
                assert_forward_error(
                    got_leaf, ref_leaf, condition=float(cond_leaf), what="remat grad params"
                )

            # Positive control: checkpoint_name tag appears in backward jaxpr iff configured.
            jaxpr_tagged = str(jax.make_jaxpr(jax.grad(lambda x_in: loss_remat(stack, x_in)))(x0))
            jaxpr_untagged = str(
                jax.make_jaxpr(
                    jax.grad(
                        lambda x_in: scan_nnx_stack(
                            stack,
                            x_in,
                            _affine_step,
                            xs=scales,
                            remat=RematConfig(
                                policy=jax.checkpoint_policies.nothing_saveable,
                                checkpoint_name_tag=None,
                                prevent_cse=False,
                            ),
                        )[0].sum()
                    )
                )(x0)
            )
            assert "layer_carry" in jaxpr_tagged
            assert "layer_carry" not in jaxpr_untagged

            # PyTree carry (s, z) with checkpoint_name_tag matches uncheckpointed forward & grad.
            z0 = jnp.array([[-0.1, 0.4, -0.2]], dtype=jnp.float64)

            def loss_pytree(
                x_in: jax.Array, z_in: jax.Array, remat_opt: RematConfig | None
            ) -> jax.Array:
                (s_f, z_f), ys = scan_nnx_stack(
                    stack, (x_in, z_in), _pytree_carry_step, xs=scales, remat=remat_opt
                )
                return jnp.sum(s_f**2) + jnp.sum(z_f**2) + jnp.sum(ys)

            pt_ref, (gs_ref, gz_ref) = jax.value_and_grad(
                lambda s_in, z_in: loss_pytree(s_in, z_in, None), argnums=(0, 1)
            )(x0, z0)
            pt_remat, (gs_remat, gz_remat) = jax.value_and_grad(
                lambda s_in, z_in: loss_pytree(s_in, z_in, remat_cfg), argnums=(0, 1)
            )(x0, z0)
            cond_pt = mixed_condition_number(
                lambda s_in, z_in: loss_pytree(s_in, z_in, None), x0, z0
            )
            cond_pt_grads: Any = mixed_condition_number(
                jax.grad(lambda s_in, z_in: loss_pytree(s_in, z_in, None), argnums=(0, 1)), x0, z0
            )
            assert_forward_error(pt_remat, pt_ref, condition=cond_pt, what="pytree remat primal")
            assert_forward_error(gs_remat, gs_ref, condition=cond_pt_grads[0], what="pytree grad s")
            assert_forward_error(gz_remat, gz_ref, condition=cond_pt_grads[1], what="pytree grad z")

    def test_mixed_param_batchstat_and_variable_state(self) -> None:
        """Handles stacks combining ``nnx.Param``, ``nnx.BatchStat``, and ``nnx.Variable``."""
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            stack = create_nnx_stack(
                lambda r: _BatchNormBlock(3, dtype=jnp.dtype(jnp.float64), rngs=r),
                3,
                rngs=nnx.Rngs(31),
            )
            x0 = jnp.array([[0.5, -0.2, 0.3], [-0.4, 0.6, 0.1]], dtype=jnp.float64)

            def unrolled(mod: _BatchNormBlock, x_in: jax.Array) -> jax.Array:
                gd, st = nnx.split(mod)
                carry = x_in
                for idx in range(3):
                    blk = nnx.merge(gd, jax.tree.map(lambda a, i=idx: a[i], st), copy=True)
                    carry = blk(carry)
                return jnp.sum(carry**2)

            def scanned(mod: _BatchNormBlock, x_in: jax.Array) -> jax.Array:
                out, _ = scan_nnx_stack(mod, x_in, _bn_step)
                return jnp.sum(out**2)

            diff_state = nnx.DiffState(0, nnx.Param)
            g_ref_params = nnx.grad(unrolled, argnums=diff_state)(stack, x0)
            g_got_params = nnx.grad(scanned, argnums=diff_state)(stack, x0)
            gd_bn, params_bn, rest_bn = nnx.split(stack, nnx.Param, ...)
            cond_bn: Any = mixed_condition_number(
                jax.grad(
                    lambda p_in: unrolled(nnx.merge(gd_bn, p_in, rest_bn, copy=True), x0),
                ),
                params_bn,
            )
            for got_leaf, ref_leaf, cond_leaf in zip(
                jax.tree.leaves(g_got_params),
                jax.tree.leaves(g_ref_params),
                jax.tree.leaves(cond_bn),
                strict=True,
            ):
                assert_forward_error(
                    got_leaf, ref_leaf, condition=float(cond_leaf), what="mixed state param grad"
                )

    def test_per_layer_prng_keys_in_xs_under_strict_promotion(self) -> None:
        """Per-layer PRNG keys in ``xs`` run under strict promotion with zero recompiles."""
        with (
            jax.numpy_dtype_promotion("strict"),
            jax.numpy_rank_promotion("raise"),
            jax.debug_nans(True),
        ):
            stack = create_nnx_stack(lambda r: _StochasticBlock(3, rngs=r), 4, rngs=nnx.Rngs(7))
            x0 = jnp.ones((2, 3), dtype=jnp.float32)
            keys_a = jax.random.split(jax.random.key(42), 4)
            keys_b = jax.random.split(jax.random.key(99), 4)

            out_a, ys_a = scan_nnx_stack(stack, x0, _stochastic_step, xs=keys_a)
            assert ys_a.shape == (4, 2, 3)
            with expect_compiles(0):
                out_b, _ = scan_nnx_stack(stack, x0, _stochastic_step, xs=keys_b)
            assert not bool(jnp.allclose(out_a, out_b))

            # Exact parity with manual unrolling on keys_a (pre-draw float32 noise so
            # mixed_condition_number widens the identical realization rather than drawing
            # an uncorrelated uint64 bitstream).
            gd, st = nnx.split(stack)
            noises_32 = jnp.stack(
                [
                    jax.random.normal(keys_a[idx], x0.shape, dtype=x0.dtype)
                    * jnp.asarray(0.1, dtype=x0.dtype)
                    for idx in range(4)
                ],
                axis=0,
            )

            def unrolled_stochastic(s_in: Any, x_in: jax.Array, n_in: jax.Array) -> jax.Array:
                carry = x_in
                for idx in range(4):
                    blk = nnx.merge(gd, jax.tree.map(lambda a, i=idx: a[i], s_in), copy=True)
                    carry = carry + blk.linear(carry) + n_in[idx]
                return carry

            ref_out = unrolled_stochastic(st, x0, noises_32)
            cond_st = mixed_condition_number(unrolled_stochastic, st, x0, noises_32)
            assert_forward_error(out_a, ref_out, condition=cond_st, what="stochastic scan parity")

    def test_single_compile_across_weight_updates_and_new_instances(self) -> None:
        """Repeated calls with updated weights or new stack instances trigger zero recompiles."""
        stack_a = create_nnx_stack(
            lambda r: _AffineBlock(3, dtype=jnp.dtype(jnp.float32), rngs=r),
            3,
            rngs=nnx.Rngs(1),
        )
        stack_b = create_nnx_stack(
            lambda r: _AffineBlock(3, dtype=jnp.dtype(jnp.float32), rngs=r),
            3,
            rngs=nnx.Rngs(2),
        )
        x0 = jnp.ones((2, 3), dtype=jnp.float32)
        scales = jnp.ones((3,), dtype=jnp.float32)

        # Warmup compilation.
        first_out, _ = scan_nnx_stack(stack_a, x0, _affine_carry_only_step, xs=scales)
        # Mutate weights in place and swap to a distinct stack instance of identical structure.
        stack_a.linear.kernel[...] = stack_a.linear.kernel[...] * jnp.asarray(
            2.0, dtype=jnp.float32
        )
        with expect_compiles(0):
            updated_out, _ = scan_nnx_stack(stack_a, x0, _affine_carry_only_step, xs=scales)
            other_out, _ = scan_nnx_stack(stack_b, x0, _affine_carry_only_step, xs=scales)

        assert not bool(jnp.allclose(first_out, updated_out))
        ref_other, _ = _unrolled_affine(stack_b, x0, scales, None, 1.0)
        gd_b, st_b = nnx.split(stack_b)
        cond_other = mixed_condition_number(
            lambda s_in, x_in, sc_in: _unrolled_affine(
                nnx.merge(gd_b, s_in, copy=True), x_in, sc_in, None, 1.0
            )[0],
            st_b,
            x0,
            scales,
        )
        assert_forward_error(other_out, ref_other, condition=cond_other, what="second stack")

    def test_inference_view_and_tree_mode_nnx_jit(self) -> None:
        """Works with ``nnx.view(..., deterministic=True)`` and ``nnx.jit(..., graph=False)``."""
        stack = create_nnx_stack(lambda r: _DropoutBlock(4, rngs=r), 2, rngs=nnx.Rngs(5))
        eval_view = nnx.view(stack, deterministic=True)
        x0 = jnp.ones((2, 4), dtype=jnp.float32)

        out1, ys1 = scan_nnx_stack(eval_view, x0, _dropout_step)
        out2, _ = scan_nnx_stack(eval_view, x0, _dropout_step)
        assert ys1 is None
        # Same compiled executable on identical inputs is bit-identical.
        np.testing.assert_array_equal(np.asarray(out1), np.asarray(out2))
        assert not stack.dropout.deterministic

        @nnx.jit(graph=False)
        def run_tree_mode(mod: _DropoutBlock, x_in: jax.Array) -> jax.Array:
            final_c, _ = scan_nnx_stack(mod, x_in, _dropout_step)
            return final_c

        out_tree = run_tree_mode(eval_view, x0)
        gd_v, st_v = nnx.split(eval_view)

        def unrolled_dropout(s_in: Any, x_in: jax.Array) -> jax.Array:
            carry = x_in
            for idx in range(2):
                blk = nnx.merge(gd_v, jax.tree.map(lambda a, i=idx: a[i], s_in), copy=True)
                carry = blk(carry)
            return carry

        ref_eval = unrolled_dropout(st_v, x0)
        cond_tree = mixed_condition_number(unrolled_dropout, st_v, x0)
        assert_forward_error(out_tree, ref_eval, condition=cond_tree, what="nnx.jit(graph=False)")

    def test_import_time_tree_mode_subprocess(self) -> None:
        """Runs in a child interpreter with ``NNX_GRAPH_MODE=false`` set before import."""
        script = "\n".join(
            [
                "import flax",
                "assert flax.config.nnx_graph_mode is False",
                "import jax.numpy as jnp",
                "from flax import nnx",
                "from substrax.control_flow import create_nnx_stack, scan_nnx_stack",
                "class B(nnx.Module):",
                "    def __init__(self, rngs): self.l = nnx.Linear(2, 2, rngs=rngs)",
                "    def __call__(self, x): return x + self.l(x)",
                "def step(blk, c, x, const, static): return blk(c), None",
                "s = create_nnx_stack(lambda r: B(r), 3, rngs=nnx.Rngs(0))",
                "out, ys = scan_nnx_stack(s, jnp.ones((2, 2)), step)",
                "assert ys is None and out.shape == (2, 2) and bool(jnp.all(jnp.isfinite(out)))",
            ]
        )
        env = child_environment(
            JaxRuntime(platforms=("cpu",), preallocate=False),
            env={"NNX_GRAPH_MODE": "false"},
        )
        result = subprocess.run(  # noqa: S603  # fixed python executable and inline test script
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert result.returncode == 0, result.stderr

    def test_stateless_module_with_explicit_length(self) -> None:
        """Supports parameterless modules when explicit ``length`` is supplied."""
        block = _StatelessScaleBlock(2.0)
        x0 = jnp.array([1.0, -3.0], dtype=jnp.float32)
        final_c, ys = scan_nnx_stack(block, x0, _stateless_step, length=3)
        # Exact power-of-two scaling (2.0**3 = 8.0) has zero IEEE-754 mantissa rounding.
        np.testing.assert_array_equal(np.asarray(final_c), np.array([8.0, -24.0], dtype=np.float32))
        assert ys.shape == (3, 2)

    def test_validation_errors(self) -> None:
        """Rejects non-positive length, non-tuple static_args, and non-RematConfig remat."""
        stack = create_nnx_stack(
            lambda r: _AffineBlock(2, dtype=jnp.dtype(jnp.float32), rngs=r),
            2,
            rngs=nnx.Rngs(0),
        )
        x0 = jnp.ones((1, 2), dtype=jnp.float32)
        with pytest.raises(ValueError, match="length"):
            scan_nnx_stack(stack, x0, _affine_carry_only_step, length=0)
        with pytest.raises(TypeError, match="static_args"):
            scan_nnx_stack(
                stack,
                x0,
                _affine_carry_only_step,
                static_args=[1.0],  # type: ignore[arg-type]
            )
        with pytest.raises(TypeError, match="remat"):
            scan_nnx_stack(
                stack,
                x0,
                _affine_carry_only_step,
                remat="invalid",  # type: ignore[arg-type]
            )
