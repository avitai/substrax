"""``substrax.rng``: keys from explicit owners, seeds folded by stream name, no silent fallback."""

from __future__ import annotations

import hashlib
import textwrap

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from substrax.rng import (
    DEFAULT_STREAM,
    DROPOUT_STREAM,
    fold_in_name,
    key_from,
    MissingRngStreamError,
    NOISE_STREAM,
    PARAMS_STREAM,
    rngs_from_seed,
    SAMPLE_STREAM,
    split_key,
    STANDARD_STREAMS,
    stream_key,
    TIMESTEP_STREAM,
)
from substrax.testing import run_python
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number


def _data(key: jax.Array) -> np.ndarray:
    return np.asarray(jax.random.key_data(key))


class TestKeyFrom:
    def test_the_first_present_stream_wins_in_the_order_given(self) -> None:
        rngs = nnx.Rngs(sample=1, default=2)

        key = key_from(rngs, streams=("dropout", "sample", "default"), context="sampling")

        assert np.array_equal(_data(key), _data(nnx.Rngs(sample=1).sample()))

    def test_a_missing_stream_raises_naming_the_context_and_the_streams(self) -> None:
        with pytest.raises(MissingRngStreamError, match=r"sampling .* 'sample' or 'default'"):
            key_from(nnx.Rngs(params=0), streams=("sample", "default"), context="sampling")

    def test_the_error_is_a_value_error(self) -> None:
        assert issubclass(MissingRngStreamError, ValueError)

    def test_a_typed_key_is_returned_as_given(self) -> None:
        key = jax.random.key(3)

        assert key_from(key, streams=("sample",), context="sampling") is key

    def test_a_raw_key_is_returned_as_given(self) -> None:
        key = jax.random.PRNGKey(3)

        assert key_from(key, streams=("sample",), context="sampling") is key

    @pytest.mark.parametrize(
        "value", [7, jnp.ones(2, dtype=jnp.float32), None, jnp.zeros((3, 2), dtype=jnp.uint32)]
    )
    def test_anything_but_a_key_or_rngs_is_a_type_error(self, value: object) -> None:
        with pytest.raises(TypeError, match="sampling"):
            key_from(value, streams=("sample",), context="sampling")  # pyright: ignore[reportArgumentType]

    def test_works_under_nnx_jit(self) -> None:
        @nnx.jit
        def draw(rngs: nnx.Rngs) -> jax.Array:
            return jax.random.normal(key_from(rngs, streams=("sample",), context="draw"), (3,))

        first = draw(nnx.Rngs(sample=0))
        second = draw(nnx.Rngs(sample=0))

        assert first.shape == (3,)
        np.testing.assert_array_equal(np.asarray(first), np.asarray(second))


class TestRngsFromSeed:
    def test_each_stream_is_the_seed_folded_by_its_name(self) -> None:
        rngs = rngs_from_seed(5, streams=("params", "dropout"))

        for name in ("params", "dropout"):
            expected = nnx.Rngs(**{name: fold_in_name(jax.random.key(5), name)})
            assert np.array_equal(_data(getattr(rngs, name)()), _data(getattr(expected, name)()))

    def test_adding_a_stream_does_not_move_the_others(self) -> None:
        two = rngs_from_seed(5, streams=("params", "dropout"))
        three = rngs_from_seed(5, streams=("params", "dropout", "sample"))

        for name in ("params", "dropout"):
            assert np.array_equal(_data(getattr(two, name)()), _data(getattr(three, name)()))

    def test_the_default_stream_is_default(self) -> None:
        rngs = rngs_from_seed(0)

        assert "default" in rngs
        assert rngs.default().shape == ()

    def test_streams_differ_from_each_other_and_from_the_seed_key(self) -> None:
        rngs = rngs_from_seed(0, streams=("params", "dropout"))
        params = _data(rngs.params())
        dropout = _data(rngs.dropout())

        assert not np.array_equal(params, dropout)
        assert not np.array_equal(params, _data(nnx.Rngs(params=jax.random.key(0)).params()))

    def test_a_negative_seed_or_an_empty_stream_list_raises(self) -> None:
        with pytest.raises(ValueError, match="seed"):
            rngs_from_seed(-1)
        with pytest.raises(ValueError, match="streams"):
            rngs_from_seed(0, streams=())


class TestSplitKey:
    def test_returns_one_key_per_requested_split(self) -> None:
        keys = split_key(jax.random.key(0), 3)

        assert keys.shape == (3,)
        assert jnp.issubdtype(keys.dtype, jax.dtypes.prng_key)

    def test_one_split_keeps_the_leading_axis(self) -> None:
        assert split_key(jax.random.key(0), 1).shape == (1,)

    def test_zero_or_fewer_splits_raise(self) -> None:
        with pytest.raises(ValueError, match="num"):
            split_key(jax.random.key(0), 0)


class TestFoldInName:
    def test_folds_in_the_blake2b_digest_of_the_name(self) -> None:
        key = jax.random.key(0)
        digest = int.from_bytes(hashlib.blake2b(b"params", digest_size=4).digest(), "big")
        assert digest < 2**31

        expected = jax.random.fold_in(key, jnp.uint32(digest))

        assert np.array_equal(_data(fold_in_name(key, "params")), _data(expected))

    def test_a_digest_above_the_signed_range_is_folded_in_unchanged(self) -> None:
        # "dropout" digests above 2**31, where a Python int would overflow int32.
        digest = int.from_bytes(hashlib.blake2b(b"dropout", digest_size=4).digest(), "big")
        assert digest >= 2**31

        key = fold_in_name(jax.random.key(0), "dropout")

        assert np.array_equal(
            _data(key), _data(jax.random.fold_in(jax.random.key(0), jnp.uint32(digest)))
        )

    def test_different_names_give_different_keys(self) -> None:
        key = jax.random.key(0)

        assert not np.array_equal(_data(fold_in_name(key, "a")), _data(fold_in_name(key, "b")))

    def test_an_empty_name_raises(self) -> None:
        with pytest.raises(ValueError, match="name"):
            fold_in_name(jax.random.key(0), "")

    def test_is_stable_across_interpreters_with_different_hash_seeds(self) -> None:
        program = textwrap.dedent(
            """
            import jax
            from substrax.rng import fold_in_name
            from substrax.testing import report
            key = fold_in_name(jax.random.key(0), "dropout")
            report([int(v) for v in jax.random.key_data(key).tolist()])
            """
        )
        results = [
            run_python(program, timeout=120, env={"PYTHONHASHSEED": seed})
            .check()
            .report_as(list[int])
            for seed in ("0", "12345")
        ]

        assert results[0] == results[1]
        assert results[0] == [int(v) for v in _data(fold_in_name(jax.random.key(0), "dropout"))]

    def test_works_under_jit(self) -> None:
        folded = jax.jit(lambda key: fold_in_name(key, "sample"))(jax.random.key(0))

        assert np.array_equal(_data(folded), _data(fold_in_name(jax.random.key(0), "sample")))


class TestStandardStreams:
    def test_the_four_names_are_defined_once_in_order(self) -> None:
        assert STANDARD_STREAMS == ("default", "params", "dropout", "sample")
        assert STANDARD_STREAMS == (
            DEFAULT_STREAM,
            PARAMS_STREAM,
            DROPOUT_STREAM,
            SAMPLE_STREAM,
        )

    def test_noise_and_timestep_stream_constants(self) -> None:
        rngs = nnx.Rngs(noise=1, timestep=2)
        assert NOISE_STREAM == "noise"
        assert TIMESTEP_STREAM == "timestep"
        assert bool(
            jnp.array_equal(
                stream_key(rngs, NOISE_STREAM), jax.random.fold_in(jax.random.key(1), 0)
            )
        )
        assert bool(
            jnp.array_equal(
                stream_key(rngs, TIMESTEP_STREAM), jax.random.fold_in(jax.random.key(2), 0)
            )
        )

    def test_noise_and_timestep_streams_under_jax_and_nnx_transforms(self) -> None:
        @nnx.jit
        def draw_pair(rngs: nnx.Rngs) -> tuple[jax.Array, jax.Array]:
            return stream_key(rngs, NOISE_STREAM), stream_key(rngs, TIMESTEP_STREAM)

        k_noise, k_time = draw_pair(nnx.Rngs(noise=7, timestep=11))
        assert bool(jnp.array_equal(k_noise, jax.random.fold_in(jax.random.key(7), 0)))
        assert bool(jnp.array_equal(k_time, jax.random.fold_in(jax.random.key(11), 0)))

        # Verify pure JAX jit, vmap, and grad compose cleanly with keys drawn via these constants.
        def loss(scale: jax.Array, key_n: jax.Array, key_t: jax.Array) -> jax.Array:
            eps = jax.random.normal(key_n, (4,), dtype=jnp.float32)
            step = jax.random.randint(key_t, (), 0, 10, dtype=jnp.int32).astype(scale.dtype)
            return jnp.sum((scale * eps + step) ** 2)

        batch_rngs = nnx.Rngs(noise=13, timestep=17)
        noise_keys = jnp.stack([stream_key(batch_rngs, NOISE_STREAM) for _ in range(3)])
        time_keys = jnp.stack([stream_key(batch_rngs, TIMESTEP_STREAM) for _ in range(3)])
        scales = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)

        grads = jax.jit(jax.vmap(jax.grad(loss)))(scales, noise_keys, time_keys)
        with jax.enable_x64(True):
            eps_rows = jax.vmap(lambda k: jax.random.normal(k, (4,), dtype=jnp.float32))(
                noise_keys
            ).astype(jnp.float64)
            step_rows = jax.vmap(lambda k: jax.random.randint(k, (), 0, 10, dtype=jnp.int32))(
                time_keys
            ).astype(jnp.float64)

            def ref_grad(s_in: jax.Array, eps_in: jax.Array, step_in: jax.Array) -> jax.Array:
                return 2.0 * jnp.sum((s_in[:, None] * eps_in + step_in[:, None]) * eps_in, axis=1)

            args_64 = (scales.astype(jnp.float64), eps_rows, step_rows)
            expected = ref_grad(*args_64)
            kappa = mixed_condition_number(ref_grad, *args_64)

        assert_forward_error(
            grads,
            expected,
            condition=kappa,
            what="jit(vmap(grad(loss))) with NOISE_STREAM and TIMESTEP_STREAM",
        )


class TestStreamKey:
    def test_the_named_stream_gives_the_key_flax_would(self) -> None:
        from substrax.rng import SAMPLE_STREAM, stream_key  # noqa: PLC0415

        key = stream_key(nnx.Rngs(sample=1, default=2), SAMPLE_STREAM)

        assert np.array_equal(_data(key), _data(nnx.Rngs(sample=1).sample()))

    def test_each_call_advances_the_stream(self) -> None:
        from substrax.rng import stream_key  # noqa: PLC0415

        rngs = nnx.Rngs(sample=1)

        assert not np.array_equal(
            _data(stream_key(rngs, "sample")), _data(stream_key(rngs, "sample"))
        )

    def test_an_unnamed_stream_falls_back_to_default_as_flax_does(self) -> None:
        from substrax.rng import stream_key  # noqa: PLC0415

        key = stream_key(nnx.Rngs(5), "sample")

        assert np.array_equal(_data(key), _data(nnx.Rngs(5).sample()))

    def test_a_missing_stream_is_flax_s_own_error(self) -> None:
        from substrax.rng import stream_key  # noqa: PLC0415

        with pytest.raises(KeyError, match="No RngStream named 'sample'"):
            stream_key(nnx.Rngs(params=1), "sample")

    @pytest.mark.parametrize(
        ("value", "named"),
        [
            (None, "NoneType"),
            (0, "int"),
            (jax.random.key(0), "typed key"),
            (jax.random.PRNGKey(0), "uint32"),
            (nnx.Rngs(sample=1).sample, "RngStream"),
        ],
        ids=["none", "int", "typed-key", "raw-key", "stream"],
    )
    def test_anything_but_an_rngs_is_refused_by_name(self, value: object, named: str) -> None:
        from substrax.rng import stream_key  # noqa: PLC0415

        with pytest.raises(TypeError, match=rf"rngs must be an nnx\.Rngs.*{named}"):
            stream_key(value, "sample")  # type: ignore[arg-type]


class TestRequireKey:
    """The guard a pure function puts on its ``key`` argument."""

    @pytest.mark.parametrize(
        "key",
        [jax.random.key(3), jax.random.PRNGKey(3)],
        ids=["typed", "legacy"],
    )
    def test_one_key_is_returned_as_given(self, key: jax.Array) -> None:
        from substrax.rng import require_key  # noqa: PLC0415

        assert require_key(key) is key

    def test_a_typed_key_of_another_implementation_is_a_key(self) -> None:
        from substrax.rng import require_key  # noqa: PLC0415

        key = jax.random.key(3, impl="rbg")

        assert require_key(key) is key

    def test_uint32_data_that_is_no_key_is_named_as_an_array_not_as_a_batch(self) -> None:
        from substrax.rng import require_key  # noqa: PLC0415

        with pytest.raises(TypeError, match=r"got an array of dtype uint32 and shape \(3,\)$"):
            require_key(jnp.zeros(3, dtype=jnp.uint32))

    @pytest.mark.parametrize(
        ("value", "named"),
        [
            (None, "NoneType"),
            (0, "int"),
            (jnp.zeros(2), r"an array of dtype float32 and shape \(2,\)"),
            (jax.random.split(jax.random.key(0), 3), r"a batch of keys of shape \(3,\)"),
            (jax.random.split(jax.random.PRNGKey(0), 3), r"a batch of keys of shape \(3,\)"),
            (nnx.Rngs(sample=1), r"an nnx\.Rngs \(pass a key drawn from it"),
            (nnx.Rngs(sample=1).sample, r"an nnx\.RngStream \(call it"),
        ],
        ids=["none", "int", "float-array", "typed-batch", "legacy-batch", "rngs", "stream"],
    )
    def test_anything_but_one_key_is_refused_by_name(self, value: object, named: str) -> None:
        from substrax.rng import require_key  # noqa: PLC0415

        with pytest.raises(TypeError, match=rf"key must be one JAX key.*got {named}"):
            require_key(value)  # type: ignore[arg-type]

    def test_the_refusal_names_the_argument_it_guards(self) -> None:
        from substrax.rng import require_key  # noqa: PLC0415

        with pytest.raises(TypeError, match="step_key must be one JAX key"):
            require_key(None, name="step_key")  # type: ignore[arg-type]

    def test_a_key_passes_inside_jit_and_as_one_row_of_a_vmap(self) -> None:
        from substrax.rng import require_key  # noqa: PLC0415

        def draw(key: jax.Array) -> jax.Array:
            return jax.random.normal(require_key(key))

        keys = jax.random.split(jax.random.key(0), 4)
        mapped = jax.jit(jax.vmap(draw))(keys)

        assert mapped.shape == (4,)
        assert np.array_equal(np.asarray(mapped[2]), np.asarray(draw(keys[2])))

    def test_a_batch_is_refused_inside_jit_too(self) -> None:
        from substrax.rng import require_key  # noqa: PLC0415

        keys = jax.random.split(jax.random.key(0), 4)
        with pytest.raises(TypeError, match="a batch of keys"):
            jax.jit(lambda batch: jax.random.key_data(require_key(batch)))(keys)


class TestLegacyKeys:
    def test_the_shape_is_the_default_implementation_s(self) -> None:
        from substrax.rng import legacy_key_shape  # noqa: PLC0415

        assert legacy_key_shape() == jax.random.PRNGKey(0).shape

    def test_the_shape_follows_the_configured_implementation(self) -> None:
        from substrax.rng import is_legacy_key, legacy_key_shape  # noqa: PLC0415

        threefry_key = jax.random.PRNGKey(0)
        with jax.default_prng_impl("rbg"):
            assert legacy_key_shape() == (4,)
            assert is_legacy_key(jax.random.PRNGKey(0))
            assert not is_legacy_key(threefry_key)

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (jax.random.PRNGKey(0), True),
            (jax.random.split(jax.random.PRNGKey(0), 3), True),
            (jax.random.key(0), False),
            (jnp.zeros((2,), jnp.int32), False),
            (jnp.zeros((3,), jnp.uint32), False),
            (jnp.zeros((), jnp.uint32), False),
            (None, False),
        ],
        ids=["one", "batch", "typed", "int32", "wrong-shape", "scalar", "none"],
    )
    def test_only_uint32_data_ending_in_one_key_s_shape_is_a_legacy_key(
        self, value: object, expected: bool
    ) -> None:
        from substrax.rng import is_legacy_key  # noqa: PLC0415

        assert is_legacy_key(value) is expected
