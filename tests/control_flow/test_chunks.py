"""Tests for ``substrax.control_flow.check_batch_size`` and ``map_in_chunks``.

Inputs and polynomial bodies use dyadic numbers so eager, ``jit``, ``vmap``, ``grad``, and
``jvp`` results are exact in both ``float32`` and ``float64`` without rounding ambiguity.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from substrax.control_flow import check_batch_size, map_in_chunks


_DTYPES = (jnp.float32, jnp.float64)
_BATCH_SIZES: list[int | None] = [None, 1, 3, 7, 16]


@pytest.fixture(params=_DTYPES, ids=lambda d: jnp.dtype(d).name)
def dtype(request: pytest.FixtureRequest) -> Iterator[Any]:
    """Run each test in float32 and float64."""
    with jax.enable_x64(request.param == jnp.float64):
        yield request.param


def _poly_pair(item: tuple[jax.Array, jax.Array]) -> dict[str, jax.Array]:
    """Dyadic polynomial over a pytree leaf pair with exact derivatives."""
    a, b = item
    return {
        "cubic": a**3 - 0.5 * a * b,
        "quad": 0.25 * b**2 + a,
    }


def _make_pytree(dtype: Any, length: int = 7) -> tuple[jax.Array, jax.Array]:
    a = jnp.asarray((np.arange(length) - 3) * 0.25, dtype=dtype)
    b = jnp.asarray((np.arange(length) + 1) * 0.5, dtype=dtype)
    return a, b


class TestCheckBatchSize:
    """Validation contract for ``check_batch_size``."""

    def test_accepts_none_and_positive_index_integers(self) -> None:
        assert check_batch_size(None) is None
        cases: list[tuple[Any, int]] = [(1, 1), (4, 4), (np.int64(3), 3), (jnp.int32(5), 5)]
        for raw, expected in cases:
            out = check_batch_size(raw)
            assert type(out) is int
            assert out == expected

    @pytest.mark.parametrize("bad", [True, False, 1.5, "2", [2], np.array([2, 3])])
    def test_rejects_non_integer_and_bool_with_type_error(self, bad: Any) -> None:
        with pytest.raises(TypeError, match="batch_size"):
            check_batch_size(bad)

    @pytest.mark.parametrize("bad", [0, -1, -7, np.int64(0)])
    def test_rejects_non_positive_with_value_error(self, bad: Any) -> None:
        with pytest.raises(ValueError, match="batch_size"):
            check_batch_size(bad)

    def test_rejects_traced_scalar_under_jit(self) -> None:
        @jax.jit
        def traced(n: jax.Array) -> int | None:
            return check_batch_size(n)  # type: ignore[arg-type]

        with pytest.raises(TypeError, match="batch_size"):
            traced(jnp.int32(2))


class TestMapInChunks:
    """Exactness, transform compatibility, and bounded-memory structure of ``map_in_chunks``."""

    @pytest.mark.parametrize("batch_size", _BATCH_SIZES)
    def test_matches_vmap_bitwise_across_batch_sizes_and_remainders(
        self, dtype: Any, batch_size: int | None
    ) -> None:
        xs = _make_pytree(dtype, length=7)
        got = map_in_chunks(_poly_pair, xs, batch_size)
        want = jax.vmap(_poly_pair)(xs)
        assert jax.tree.structure(got) == jax.tree.structure(want)
        for g_leaf, w_leaf in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
            assert g_leaf.dtype == w_leaf.dtype
            np.testing.assert_array_equal(np.asarray(g_leaf), np.asarray(w_leaf))

    def test_batch_size_none_uses_single_vmap_without_scan_loop(self, dtype: Any) -> None:
        xs = _make_pytree(dtype, length=7)
        jaxpr = jax.make_jaxpr(lambda inp: map_in_chunks(_poly_pair, inp, None))(xs)
        primitives = {eqn.primitive.name for eqn in jaxpr.jaxpr.eqns}
        assert "scan" not in primitives

    def test_chunked_path_lowers_to_rematerialized_scan(self, dtype: Any) -> None:
        xs = _make_pytree(dtype, length=7)
        jaxpr = jax.make_jaxpr(lambda inp: map_in_chunks(_poly_pair, inp, 3))(xs)
        primitives = {eqn.primitive.name for eqn in jaxpr.jaxpr.eqns}
        assert "scan" in primitives
        assert "remat2" in str(jaxpr)

    @pytest.mark.parametrize("batch_size", [None, 1, 3])
    def test_jit_vmap_grad_and_jvp_match_reference_bitwise(
        self, dtype: Any, batch_size: int | None
    ) -> None:
        xs = _make_pytree(dtype, length=7)

        def mapped(inp: tuple[jax.Array, jax.Array]) -> dict[str, jax.Array]:
            return map_in_chunks(_poly_pair, inp, batch_size)

        def ref(inp: tuple[jax.Array, jax.Array]) -> dict[str, jax.Array]:
            return jax.vmap(_poly_pair)(inp)

        # jit
        got_jit = jax.jit(mapped)(xs)
        want_jit = ref(xs)
        for g_leaf, w_leaf in zip(jax.tree.leaves(got_jit), jax.tree.leaves(want_jit), strict=True):
            np.testing.assert_array_equal(np.asarray(g_leaf), np.asarray(w_leaf))

        # vmap over an outer batch of problems
        outer_xs = jax.tree.map(lambda leaf: jnp.stack([leaf, -0.5 * leaf, 2.0 * leaf]), xs)
        got_vmap = jax.vmap(mapped)(outer_xs)
        want_vmap = jax.vmap(ref)(outer_xs)
        for g_leaf, w_leaf in zip(
            jax.tree.leaves(got_vmap), jax.tree.leaves(want_vmap), strict=True
        ):
            np.testing.assert_array_equal(np.asarray(g_leaf), np.asarray(w_leaf))

        # grad (reverse-mode AD through vmap and checkpointed lax.map)
        def loss(fn: Any, inp: tuple[jax.Array, jax.Array]) -> jax.Array:
            out = fn(inp)
            return jnp.sum(out["cubic"] ** 2 + out["quad"])

        got_grad = jax.grad(lambda inp: loss(mapped, inp))(xs)
        want_grad = jax.grad(lambda inp: loss(ref, inp))(xs)
        for g_leaf, w_leaf in zip(
            jax.tree.leaves(got_grad), jax.tree.leaves(want_grad), strict=True
        ):
            np.testing.assert_array_equal(np.asarray(g_leaf), np.asarray(w_leaf))

        # jvp (forward-mode AD)
        tangents = (jnp.full_like(xs[0], 0.5), jnp.full_like(xs[1], -0.25))
        got_primal, got_tangent = jax.jvp(mapped, (xs,), (tangents,))
        want_primal, want_tangent = jax.jvp(ref, (xs,), (tangents,))
        for g_leaf, w_leaf in zip(
            jax.tree.leaves((got_primal, got_tangent)),
            jax.tree.leaves((want_primal, want_tangent)),
            strict=True,
        ):
            np.testing.assert_array_equal(np.asarray(g_leaf), np.asarray(w_leaf))

    def test_chunked_intermediates_and_compiled_temp_memory_scale_with_batch_size(self) -> None:
        """Chunking bounds traced forward/VJP intermediates and compiled reverse temp memory."""
        xs = jax.random.normal(jax.random.key(0), (64, 128), dtype=jnp.float32)
        weight = jax.random.normal(jax.random.key(1), (128, 128), dtype=jnp.float32)

        def heavy_elem(x: jax.Array, w: jax.Array) -> jax.Array:
            mat = jnp.outer(x, x) @ w
            mat = jnp.tanh(mat)
            return jnp.sum(mat * mat)

        def _max_intermediate(fn: Any) -> int:
            def walk(jaxpr: Any) -> Iterator[int]:
                for eqn in jaxpr.eqns:
                    for var in eqn.outvars:
                        yield int(np.prod(var.aval.shape))
                    for param in eqn.params.values():
                        for sub in param if isinstance(param, tuple | list) else (param,):
                            if hasattr(sub, "jaxpr"):
                                yield from walk(sub.jaxpr)

            return max(walk(jax.make_jaxpr(fn)(xs, weight).jaxpr))

        def loss_fn(batch_size: int | None) -> Any:
            return lambda inp, w: jnp.sum(
                map_in_chunks(lambda e: heavy_elem(e, w), inp, batch_size)
            )

        one_chunk_bound = 4 * 128 * 128
        # Positive control: batch_size=None materializes all 64 * 128 * 128 intermediates.
        assert _max_intermediate(loss_fn(None)) > one_chunk_bound
        assert _max_intermediate(jax.grad(loss_fn(None))) > one_chunk_bound
        # Chunked forward and reverse jaxprs never exceed one chunk of intermediates.
        assert _max_intermediate(loss_fn(4)) <= one_chunk_bound
        assert _max_intermediate(jax.grad(loss_fn(4))) <= one_chunk_bound

        # Compiled reverse-pass temp memory scales down with smaller chunk size on every backend.
        mem_16_stats = jax.jit(jax.grad(loss_fn(16))).lower(xs, weight).compile().memory_analysis()
        mem_4_stats = jax.jit(jax.grad(loss_fn(4))).lower(xs, weight).compile().memory_analysis()
        assert mem_16_stats is not None
        assert mem_4_stats is not None
        assert mem_4_stats.temp_size_in_bytes > 0
        assert mem_4_stats.temp_size_in_bytes < mem_16_stats.temp_size_in_bytes

    @pytest.mark.parametrize(
        ("low_dtype", "rows", "stagnated"),
        [
            (jnp.bfloat16, 2048, 1024.0),
            (jnp.float16, 16384, 8192.0),
        ],
    )
    def test_shared_low_precision_operand_grad_matches_exact_row_count(
        self, low_dtype: Any, rows: int, stagnated: float
    ) -> None:
        """Explicit shared narrow-float operands accumulate chunk gradients in float32."""
        xs = jnp.ones((rows, 8), dtype=low_dtype)
        w = jnp.ones(8, dtype=low_dtype)
        expected = np.full(8, float(rows), dtype=np.float32)

        def _closed_loss(weight: jax.Array, inp: jax.Array) -> jax.Array:
            return jnp.sum(
                map_in_chunks(
                    lambda row: (row * weight).astype(low_dtype), inp, batch_size=4
                ).astype(jnp.float32)
            )

        def _shared_loss(
            weight: jax.Array, inp: jax.Array, *, batch_size: int | None = 4
        ) -> jax.Array:
            return jnp.sum(
                map_in_chunks(
                    lambda row, sh: (row * sh).astype(low_dtype),
                    inp,
                    batch_size=batch_size,
                    shared=weight,
                ).astype(jnp.float32)
            )

        # Positive control: closing over w without shared= stagnates in the narrow scan carry.
        grad_closed = jax.jit(jax.grad(_closed_loss))(w, xs)
        np.testing.assert_array_equal(
            np.asarray(grad_closed, dtype=np.float32),
            np.full(8, stagnated, dtype=np.float32),
        )

        with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
            for bsize in (None, 4):
                grad_shared = jax.jit(
                    jax.grad(lambda wt, inp, bs=bsize: _shared_loss(wt, inp, batch_size=bs))
                )(w, xs)
                assert grad_shared.dtype == low_dtype
                np.testing.assert_array_equal(np.asarray(grad_shared, dtype=np.float32), expected)

    @pytest.mark.parametrize("low_dtype", [jnp.bfloat16, jnp.float16])
    def test_shared_forward_and_jvp_match_chunked_path_bitwise_across_seeds(
        self, low_dtype: Any
    ) -> None:
        """Forward outputs and JVP tangents match the existing chunked path bit for bit."""
        for seed in range(10):
            k1, k2, k3 = jax.random.split(jax.random.key(seed), 3)
            xs = jax.random.normal(k1, (32, 8), dtype=jnp.float32).astype(low_dtype)
            w = jax.random.normal(k2, (8, 8), dtype=jnp.float32).astype(low_dtype)
            tw = jax.random.normal(k3, (8, 8), dtype=jnp.float32).astype(low_dtype)

            def _body(row: jax.Array, sh: jax.Array) -> jax.Array:
                return jnp.tanh(row @ sh).astype(low_dtype)

            def _chunked_shared(weight: jax.Array, inp: jax.Array = xs) -> jax.Array:
                return map_in_chunks(_body, inp, batch_size=4, shared=weight)

            def _chunked_closed(weight: jax.Array, inp: jax.Array = xs) -> jax.Array:
                return map_in_chunks(lambda row: _body(row, weight), inp, batch_size=4)

            p_shared, t_shared = jax.jvp(_chunked_shared, (w,), (tw,))
            p_closed, t_closed = jax.jvp(_chunked_closed, (w,), (tw,))
            assert p_shared.dtype == low_dtype
            assert t_shared.dtype == low_dtype
            np.testing.assert_array_equal(
                np.asarray(p_shared).view(np.uint16), np.asarray(p_closed).view(np.uint16)
            )
            np.testing.assert_array_equal(
                np.asarray(t_shared).view(np.uint16), np.asarray(t_closed).view(np.uint16)
            )

    @pytest.mark.parametrize("low_dtype", [jnp.bfloat16, jnp.float16])
    def test_shared_reverse_scan_carry_uses_float32_cotangent(self, low_dtype: Any) -> None:
        """Reverse scan carry for a narrow-float shared operand is float32 in the jaxpr."""
        xs = jnp.ones((32, 8), dtype=low_dtype)
        w = jnp.ones(8, dtype=low_dtype)

        def _reverse_scan_carry_dtypes(fn: Any) -> list[tuple[tuple[int, ...], jnp.dtype]]:
            jaxpr = jax.make_jaxpr(jax.grad(fn))(w, xs).jaxpr
            out: list[tuple[tuple[int, ...], jnp.dtype]] = []
            for eqn in jaxpr.eqns:
                if eqn.primitive.name == "scan" and eqn.params.get("reverse"):
                    for var in eqn.outvars:
                        aval: Any = var.aval
                        out.append((aval.shape, aval.dtype))
            return out

        def _closed(weight: jax.Array, inp: jax.Array) -> jax.Array:
            return jnp.sum(
                map_in_chunks(lambda row: row * weight, inp, batch_size=4).astype(jnp.float32)
            )

        def _shared(weight: jax.Array, inp: jax.Array) -> jax.Array:
            return jnp.sum(
                map_in_chunks(lambda row, sh: row * sh, inp, batch_size=4, shared=weight).astype(
                    jnp.float32
                )
            )

        # Positive control: closing over w carries the narrow dtype.
        assert ((8,), jnp.dtype(low_dtype)) in _reverse_scan_carry_dtypes(_closed)
        assert ((8,), jnp.dtype(jnp.float32)) not in _reverse_scan_carry_dtypes(_closed)
        # With shared=, the reverse scan carry promotes to float32.
        assert ((8,), jnp.dtype(jnp.float32)) in _reverse_scan_carry_dtypes(_shared)
        assert ((8,), jnp.dtype(low_dtype)) not in _reverse_scan_carry_dtypes(_shared)

    def test_shared_operand_transforms_and_nnx_state_under_strict_promotion(self) -> None:
        """shared composes under jit, vmap(grad), outer scan, and nnx.jit with NNX state."""
        xs = jnp.ones((2048, 4), dtype=jnp.bfloat16)
        weight = jnp.ones(4, dtype=jnp.bfloat16)
        mask = jnp.array([True, True, False, True])
        shared_tree = {
            "w": weight,
            "scale": jnp.ones(4, dtype=jnp.float32),
            "mask": mask,
            "unused": None,
            "tag": jnp.int32(2),
        }

        def _body(row: jax.Array, sh: dict[str, Any]) -> jax.Array:
            prod = row * sh["w"]
            return jnp.where(sh["mask"], prod, jnp.zeros_like(prod))

        def _loss(w: jax.Array, inp: jax.Array) -> jax.Array:
            sh = {**shared_tree, "w": w}
            return jnp.sum(map_in_chunks(_body, inp, batch_size=4, shared=sh).astype(jnp.float32))

        expected_g = np.array([2048.0, 2048.0, 0.0, 2048.0], dtype=np.float32)

        with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
            # jit(grad)
            g_jit = jax.jit(jax.grad(_loss))(weight, xs)
            assert g_jit.dtype == jnp.bfloat16
            np.testing.assert_array_equal(np.asarray(g_jit, dtype=np.float32), expected_g)

            # vmap(grad) over an outer batch of problems
            outer_xs = jnp.stack([xs, xs * jnp.asarray(2.0, dtype=jnp.bfloat16)], axis=0)
            g_vmap = jax.vmap(lambda batch: jax.grad(_loss)(weight, batch))(outer_xs)
            assert g_vmap.dtype == jnp.bfloat16
            np.testing.assert_array_equal(
                np.asarray(g_vmap, dtype=np.float32),
                np.stack([expected_g, 2.0 * expected_g], axis=0),
            )

            # Outer lax.scan over batches
            def _scan_step(carry: jax.Array, batch: jax.Array) -> tuple[jax.Array, jax.Array]:
                g = jax.grad(_loss)(weight, batch).astype(jnp.float32)
                return carry + g, g

            scan_sum, scan_grads = jax.lax.scan(
                _scan_step, jnp.zeros(4, dtype=jnp.float32), outer_xs
            )
            assert scan_grads.shape == (2, 4)
            np.testing.assert_array_equal(np.asarray(scan_sum, dtype=np.float32), 3.0 * expected_g)

            # nnx.jit and nnx.value_and_grad with shared as NNX state
            class _SharedScale(nnx.Module):
                def __init__(self) -> None:
                    self.w = nnx.Param(jnp.ones(4, dtype=jnp.bfloat16))

                def __call__(self, inp: jax.Array) -> jax.Array:
                    graphdef, state = nnx.split(self)

                    def _step(row: jax.Array, st: Any) -> jax.Array:
                        mod = nnx.merge(graphdef, st)
                        return row * mod.w[...]

                    return map_in_chunks(_step, inp, batch_size=4, shared=state)

            module = _SharedScale()

            @nnx.jit
            def _nnx_grad(mod: _SharedScale, inp: jax.Array) -> Any:
                return nnx.grad(lambda m: jnp.sum(m(inp).astype(jnp.float32)))(mod)

            nnx_grads = _nnx_grad(module, xs)
            w_grad = nnx_grads["w"][...]
            assert w_grad.dtype == jnp.bfloat16
            np.testing.assert_array_equal(
                np.asarray(w_grad, dtype=np.float32),
                np.full(4, 2048.0, dtype=np.float32),
            )
