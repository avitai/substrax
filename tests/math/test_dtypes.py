"""Tests for strict-promotion dtype helpers and masked non-finite sanitization."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from flax.nnx.nn import dtypes as flax_dtypes
from flax.typing import PromoteDtypeFn

from substrax.math import (
    as_bool_mask,
    promote_dtype,
    promote_dtypes,
    sanitize_masked_nonfinite,
    working_float_dtype,
)
from substrax.testing.accuracy import assert_forward_error


class TestPromoteDtypes:
    """Tests for :func:`substrax.math.promote_dtypes`."""

    @pytest.mark.parametrize("x64", [False, True])
    def test_strict_promotion_pairs(self, x64: bool) -> None:
        """Promotes mixed dtypes, arrays, and scalars cleanly under strict promotion."""
        with jax.enable_x64(x64), jax.numpy_dtype_promotion("strict"):
            assert promote_dtypes(jnp.bfloat16, jnp.float32) == jnp.dtype(jnp.float32)
            assert promote_dtypes(jnp.float32, jnp.int32) == jnp.dtype(jnp.float32)
            assert promote_dtypes(jnp.float32, jnp.bool_) == jnp.dtype(jnp.float32)
            expected_wide = jnp.dtype(jnp.float64 if x64 else jnp.float32)
            assert promote_dtypes(jnp.bfloat16, jnp.float64) == expected_wide
            assert promote_dtypes(
                jnp.ones((2,), dtype=jnp.bfloat16),
                jnp.ones((2,), dtype=jnp.float32),
            ) == jnp.dtype(jnp.float32)

    def test_empty_raises_value_error(self) -> None:
        """Calling promote_dtypes with no arguments raises ValueError."""
        with pytest.raises(ValueError, match="at least one"):
            promote_dtypes()


class TestWorkingFloatDtype:
    """Tests for :func:`substrax.math.working_float_dtype`."""

    @pytest.mark.parametrize("x64", [False, True])
    def test_narrow_and_integer_inputs_promote_to_float32(self, x64: bool) -> None:
        """Half-precision, integer, and boolean inputs promote to float32 without widening."""
        with jax.enable_x64(x64), jax.numpy_dtype_promotion("strict"):
            for value in (
                jnp.bfloat16,
                jnp.float16,
                jnp.float32,
                jnp.int32,
                jnp.int64,
                jnp.bool_,
                jnp.ones((2,), dtype=jnp.bfloat16),
                jnp.ones((2,), dtype=jnp.int32),
                jnp.ones((2,), dtype=jnp.bool_),
            ):
                assert working_float_dtype(value) == jnp.dtype(jnp.float32)
            assert working_float_dtype(jnp.float32, jnp.int32) == jnp.dtype(jnp.float32)
            assert working_float_dtype(jnp.float32, jnp.bool_) == jnp.dtype(jnp.float32)
            assert working_float_dtype(jnp.bfloat16, jnp.int32) == jnp.dtype(jnp.float32)
            assert working_float_dtype() == jnp.dtype(jnp.float32)

    def test_preserves_float64_and_complex128_when_x64_enabled(self) -> None:
        """Preserves wide float64 and complex128 inputs under jax.enable_x64(True)."""
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"):
            assert working_float_dtype(jnp.float64) == jnp.dtype(jnp.float64)
            assert working_float_dtype(jnp.bfloat16, jnp.float64) == jnp.dtype(jnp.float64)
            assert working_float_dtype(
                jnp.ones((2,), dtype=jnp.float32),
                jnp.ones((2,), dtype=jnp.float64),
            ) == jnp.dtype(jnp.float64)
            assert working_float_dtype(jnp.complex64) == jnp.dtype(jnp.complex64)
            assert working_float_dtype(jnp.complex128) == jnp.dtype(jnp.complex128)

    def test_canonicalizes_float64_when_x64_disabled(self) -> None:
        """Canonicalizes float64 inputs and min_dtype to float32 when x64 is disabled."""
        with jax.enable_x64(False), jax.numpy_dtype_promotion("strict"):
            assert working_float_dtype(jnp.float64) == jnp.dtype(jnp.float32)
            assert working_float_dtype(min_dtype=jnp.float64) == jnp.dtype(jnp.float32)
            assert working_float_dtype(jnp.float32, min_dtype=jnp.float64) == jnp.dtype(jnp.float32)

    def test_custom_min_dtype_and_validation(self) -> None:
        """Honors custom real-floating min_dtype and rejects non-floating min_dtype."""
        with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"):
            assert working_float_dtype(jnp.float32, min_dtype=jnp.float64) == jnp.dtype(jnp.float64)
            assert working_float_dtype(jnp.float16, min_dtype=jnp.float16) == jnp.dtype(jnp.float16)
            assert working_float_dtype(jnp.bfloat16, min_dtype=jnp.float16) == jnp.dtype(
                jnp.float32
            )
        for bad_min in (None, jnp.int32, jnp.bool_, jnp.complex64):
            with pytest.raises(TypeError, match="real floating"):
                working_float_dtype(jnp.float32, min_dtype=bad_min)  # type: ignore[arg-type]

    @pytest.mark.parametrize("x64", [False, True])
    def test_associativity_commutativity_and_weak_scalars(self, x64: bool) -> None:
        """Satisfies lattice commutativity and associativity, including weak Python scalars."""
        with jax.enable_x64(x64), jax.numpy_dtype_promotion("strict"):
            # Weak float scalars paired with int32/bool_/bfloat16 stay at float32, while
            # strong float64 arrays preserve float64 under x64=True.
            assert working_float_dtype(jnp.int32, 1.0) == jnp.dtype(jnp.float32)
            assert working_float_dtype(jnp.bool_, 1.0) == jnp.dtype(jnp.float32)
            assert working_float_dtype(jnp.bfloat16, 1.0) == jnp.dtype(jnp.float32)
            expected_wide = jnp.dtype(jnp.float64 if x64 else jnp.float32)
            assert working_float_dtype(jnp.asarray([1.0, 2.0])) == expected_wide
            assert working_float_dtype(jnp.float64, 1.0) == expected_wide

            candidates = (
                jnp.bool_,
                jnp.int8,
                jnp.int32,
                jnp.int64,
                jnp.bfloat16,
                jnp.float16,
                jnp.float32,
                jnp.float64,
                jnp.complex64,
                jnp.complex128,
                1,
                1.0,
            )
            for a in candidates:
                for b in candidates:
                    ab = working_float_dtype(a, b)
                    ba = working_float_dtype(b, a)
                    assert ab == ba
                    assert ab == working_float_dtype(working_float_dtype(a), b)
                    assert promote_dtypes(a, b) == promote_dtypes(b, a)


class TestAsBoolMask:
    """Tests for :func:`substrax.math.as_bool_mask`."""

    def test_bool_passthrough(self) -> None:
        """Boolean JAX arrays pass through without copying or changing dtype."""
        with jax.numpy_dtype_promotion("strict"):
            mask = jnp.array([True, False, True], dtype=jnp.bool_)
            out = as_bool_mask(mask)
            assert out is mask
            assert out.dtype == jnp.bool_

    @pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32, jnp.float64])
    def test_floating_masks_treat_nan_and_nonpositive_as_false(self, dtype: jnp.dtype) -> None:
        """Floating masks map positive values to True and 0/-0/negative/NaN/-inf to False."""
        use_x64 = dtype == jnp.float64
        with jax.enable_x64(use_x64):
            raw = jnp.array([1.0, 0.0, -0.0, -2.0, jnp.nan, -jnp.inf, jnp.inf], dtype=dtype)
            expected = np.array([True, False, False, False, False, False, True], dtype=bool)
            with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
                out = as_bool_mask(raw)
                assert out.dtype == jnp.bool_
                np.testing.assert_array_equal(np.asarray(out), expected)
                out_jit = jax.jit(as_bool_mask)(raw)
                np.testing.assert_array_equal(np.asarray(out_jit), expected)

    @pytest.mark.parametrize(
        "dtype",
        [jnp.int8, jnp.int16, jnp.int32, jnp.int64, jnp.uint8, jnp.uint32],
    )
    def test_integer_masks(self, dtype: jnp.dtype) -> None:
        """Integer masks map positive values to True and non-positive to False in strict mode."""
        use_x64 = dtype == jnp.int64
        with jax.enable_x64(use_x64), jax.numpy_dtype_promotion("strict"):
            is_signed = jnp.issubdtype(dtype, jnp.signedinteger)
            raw = (
                jnp.array([-2, -1, 0, 1, 2], dtype=dtype)
                if is_signed
                else jnp.array([0, 1, 2], dtype=dtype)
            )
            expected = (
                np.array([False, False, False, True, True])
                if is_signed
                else np.array([False, True, True])
            )
            out = jax.jit(as_bool_mask)(raw)
            assert out.dtype == jnp.bool_
            np.testing.assert_array_equal(np.asarray(out), expected)

    def test_python_scalars_and_numpy_arrays(self) -> None:
        """Python scalars and NumPy arrays convert cleanly under strict promotion."""
        with jax.numpy_dtype_promotion("strict"):
            for val, expected in (
                (True, True),
                (False, False),
                (0, False),
                (1, True),
                (-3, False),
                (0.0, False),
                (1.5, True),
                (-2.5, False),
                (float("nan"), False),
                (float("-inf"), False),
                (float("inf"), True),
            ):
                out = as_bool_mask(val)
                assert out.dtype == jnp.bool_
                assert out.shape == ()
                assert bool(out) is expected
            np_mask = np.array([1.0, 0.0, np.nan, -1.0], dtype=np.float32)
            np.testing.assert_array_equal(
                np.asarray(as_bool_mask(np_mask)),
                np.array([True, False, False, False]),
            )

    def test_complex_mask_raises_type_error(self) -> None:
        """Complex masks are rejected with TypeError."""
        with pytest.raises(TypeError, match="complex"):
            as_bool_mask(jnp.array([1.0 + 0.0j], dtype=jnp.complex64))


class TestSanitizeMaskedNonfinite:
    """Tests for :func:`substrax.math.sanitize_masked_nonfinite`."""

    @pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32, jnp.float64])
    def test_preserves_finite_masked_values_and_active_nans(self, dtype: jnp.dtype) -> None:
        """Replaces only inactive non-finite entries with 0 while keeping finite and active ones."""
        use_x64 = dtype == jnp.float64
        with jax.enable_x64(use_x64), jax.numpy_dtype_promotion("strict"):
            # Row 0: active finite; Row 1: inactive finite (must stay 7.5!);
            # Row 2: inactive NaN/Inf/-Inf (must become 0.0); Row 3: active NaN (must stay NaN).
            x = jnp.array(
                [
                    [1.5, -2.0, 3.0],
                    [7.5, -4.0, 2.0],
                    [jnp.nan, jnp.inf, -jnp.inf],
                    [jnp.nan, 1.0, 2.0],
                ],
                dtype=dtype,
            )
            mask = jnp.array([[True], [False], [False], [True]])
            out = sanitize_masked_nonfinite(x, mask)
            assert out.dtype == dtype
            np.testing.assert_array_equal(np.asarray(out[0]), np.asarray(x[0]))
            np.testing.assert_array_equal(np.asarray(out[1]), np.asarray(x[1]))
            np.testing.assert_array_equal(
                np.asarray(out[2]), np.zeros(3, dtype=np.asarray(x).dtype)
            )
            assert bool(jnp.isnan(out[3, 0]))
            np.testing.assert_array_equal(np.asarray(out[3, 1:]), np.asarray(x[3, 1:]))

    @pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32, jnp.float64])
    def test_jit_vmap_grad_and_jacfwd_under_debug_nans(self, dtype: jnp.dtype) -> None:
        """Masked NaN/Inf inputs yield exact finite gradients under jit, vmap, and debug_nans."""
        use_x64 = dtype == jnp.float64
        with jax.enable_x64(use_x64):
            # Active rows 0, 1; inactive finite row 2 (zero weight -> influence grad preserved);
            # inactive non-finite row 3 (NaN/Inf -> zeroed before arithmetic).
            x = jnp.array(
                [[2.0, -3.0], [4.0, 5.0], [6.0, -1.0], [jnp.nan, jnp.inf]],
                dtype=dtype,
            )
            w = jnp.array([1.5, 0.5, 0.0, 0.0], dtype=dtype)
            x_batch = jnp.stack([x, x], axis=0)
            w_batch = jnp.stack([w, w], axis=0)

            with (
                jax.numpy_dtype_promotion("strict"),
                jax.numpy_rank_promotion("raise"),
                jax.debug_nans(True),
                jax.debug_infs(True),
            ):

                def weighted_sq_loss(arr: jax.Array, weights: jax.Array) -> jax.Array:
                    clean = sanitize_masked_nonfinite(arr, weights[:, None])
                    return jnp.sum(weights[:, None] * jnp.square(clean))

                val, (gx, gw) = jax.jit(jax.value_and_grad(weighted_sq_loss, argnums=(0, 1)))(x, w)
                assert bool(jnp.isfinite(val))
                assert bool(jnp.all(jnp.isfinite(gx)))
                assert bool(jnp.all(jnp.isfinite(gw)))

                # Exact analytical values and Gohberg-Koltracht mixed condition numbers:
                # val = sum(w * x^2) has kappa = 1 (from w) + 2 (from x^2) = 3.0.
                # dL/dx = 2 * w * x and dL/dw = sum(x^2) each have kappa = 2.0.
                assert_forward_error(
                    val, jnp.asarray(40.0, dtype=dtype), condition=3.0, what="loss"
                )
                expected_gx = jnp.array(
                    [[6.0, -9.0], [4.0, 5.0], [0.0, 0.0], [0.0, 0.0]],
                    dtype=dtype,
                )
                expected_gw = jnp.array([13.0, 41.0, 37.0, 0.0], dtype=dtype)
                assert_forward_error(gx, expected_gx, condition=2.0, what="dL/dx")
                assert_forward_error(gw, expected_gw, condition=2.0, what="dL/dw")

                # Forward-mode AD (jacfwd) agrees with reverse-mode AD.
                jf_x = jax.jit(jax.jacfwd(weighted_sq_loss, argnums=0))(x, w)
                assert bool(jnp.all(jnp.isfinite(jf_x)))
                assert_forward_error(jf_x, expected_gx, condition=2.0, what="jacfwd dL/dx")

                # vmap over batch axis.
                batched_vals = jax.jit(jax.vmap(weighted_sq_loss))(x_batch, w_batch)
                assert_forward_error(
                    batched_vals,
                    jnp.asarray([40.0, 40.0], dtype=dtype),
                    condition=3.0,
                    what="vmap loss",
                )

    def test_complex_scalar_rank_promotion_and_shape_validation(self) -> None:
        """Handles complex dtypes, 0-d scalars, lower-rank masks, and rejects oversized masks."""
        with (
            jax.enable_x64(True),
            jax.numpy_dtype_promotion("strict"),
            jax.numpy_rank_promotion("raise"),
        ):
            for ctype, rtype in ((jnp.complex64, jnp.float32), (jnp.complex128, jnp.float64)):
                z = jnp.array(
                    [
                        1.0 + 2.0j,
                        3.0 - 4.0j,
                        complex(1.0, np.nan),
                        complex(np.inf, 1.0),
                        complex(np.nan, 0.0),
                    ],
                    dtype=ctype,
                )
                mask_c = jnp.array([True, False, False, False, True])
                out_z = sanitize_masked_nonfinite(z, mask_c)
                assert out_z.dtype == ctype
                assert out_z.shape == z.shape
                np.testing.assert_array_equal(
                    np.asarray(out_z[:4]),
                    np.array(
                        [1.0 + 2.0j, 3.0 - 4.0j, 0.0 + 0.0j, 0.0 + 0.0j], dtype=np.dtype(ctype)
                    ),
                )
                assert bool(jnp.isnan(out_z[4]))

                # Complex AD under debug_nans + debug_infs with inactive mixed real/imag NaN/Inf.
                w_c = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=rtype)
                z_sub = z[:4]
                with jax.debug_nans(True), jax.debug_infs(True):

                    def complex_loss(arr: jax.Array, weights: jax.Array) -> jax.Array:
                        clean = sanitize_masked_nonfinite(arr, weights)
                        return jnp.sum(weights * (clean.real**2 + clean.imag**2))

                    val_c, g_z = jax.jit(jax.value_and_grad(complex_loss))(z_sub, w_c)
                    assert bool(jnp.isfinite(val_c))
                    assert bool(jnp.all(jnp.isfinite(g_z)))
                    assert_forward_error(
                        val_c, jnp.asarray(5.0, dtype=rtype), condition=3.0, what="complex loss"
                    )
                    # JAX grad on holomorphic/real loss returns conjugate gradient 2*w*conj(z).
                    expected_gz = jnp.array(
                        [2.0 - 4.0j, 0.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j], dtype=ctype
                    )
                    assert_forward_error(
                        g_z.real, expected_gz.real, condition=2.0, what="complex grad real"
                    )
                    assert_forward_error(
                        g_z.imag, expected_gz.imag, condition=2.0, what="complex grad imag"
                    )

            # NumPy array input works identically to JAX arrays.
            np_x = np.array([2.0, np.nan], dtype=np.float32)
            out_np = sanitize_masked_nonfinite(np_x, np.array([True, False]))
            np.testing.assert_array_equal(
                np.asarray(out_np), np.array([2.0, 0.0], dtype=np.float32)
            )

            # Lower-rank broadcastable mask under rank_promotion="raise".
            x2d = jnp.array([[1.0, jnp.nan], [2.0, jnp.inf]], dtype=jnp.float32)
            out2d = sanitize_masked_nonfinite(x2d, jnp.array([True, False]))
            assert out2d.shape == (2, 2)
            np.testing.assert_array_equal(
                np.asarray(out2d), np.array([[1.0, 0.0], [2.0, 0.0]], dtype=np.float32)
            )

            # 0-d scalar input and mask.
            out0d = sanitize_masked_nonfinite(
                jnp.asarray(jnp.nan, dtype=jnp.float32), jnp.asarray(False)
            )
            assert out0d.shape == ()
            assert float(out0d) == 0.0

            # Larger or incompatible masks raise ValueError for both float and integer inputs.
            with pytest.raises(ValueError, match="broadcast"):
                sanitize_masked_nonfinite(
                    jnp.array([1.0, 2.0], dtype=jnp.float32),
                    jnp.ones((2, 2), dtype=bool),
                )
            with pytest.raises(ValueError, match="broadcast"):
                sanitize_masked_nonfinite(
                    jnp.array([1, 2, 3], dtype=jnp.int32),
                    jnp.array([True, False]),
                )

    def test_integer_input_returns_unchanged(self) -> None:
        """Non-inexact integer arrays are always finite and pass through unchanged."""
        with jax.numpy_dtype_promotion("strict"), jax.numpy_rank_promotion("raise"):
            arr = jnp.array([1, 2, 3], dtype=jnp.int32)
            out = sanitize_masked_nonfinite(arr, jnp.array([True, False, True]))
            assert out is arr
            assert out.dtype == jnp.int32


class TestPromoteDtype:
    """Tests for :func:`substrax.math.promote_dtype`."""

    @pytest.mark.parametrize("x64", [False, True])
    @pytest.mark.parametrize("inexact", [True, False])
    def test_matches_flax_promote_dtype_and_runs_under_strict(
        self, x64: bool, inexact: bool
    ) -> None:
        """Matches ``flax.nnx.nn.dtypes.promote_dtype`` across dtypes under strict promotion."""
        dtypes_list = [
            jnp.bfloat16,
            jnp.float16,
            jnp.float32,
            jnp.float64 if x64 else jnp.float32,
            jnp.int16,
            jnp.int32,
            jnp.bool_,
            jnp.complex64,
        ]
        with jax.enable_x64(x64):
            arrays = [jnp.ones((2,), dtype=dt) for dt in dtypes_list]
            for a in arrays:
                for b in arrays:
                    with jax.numpy_dtype_promotion("standard"):
                        ref_a, ref_none, ref_b = flax_dtypes.promote_dtype(
                            (a, None, b), inexact=inexact
                        )
                    with (
                        jax.numpy_dtype_promotion("strict"),
                        jax.numpy_rank_promotion("raise"),
                        jax.debug_nans(True),
                        jax.debug_infs(True),
                    ):
                        got_a, got_none, got_b = promote_dtype((a, None, b), inexact=inexact)
                    assert got_none is None
                    assert ref_none is None
                    assert got_a.dtype == ref_a.dtype
                    assert got_b.dtype == ref_b.dtype

    def test_explicit_dtype_none_placeholders_and_validation(self) -> None:
        """Handles explicit dtype overrides, None-only tuples, non-JAX inputs, and errors."""
        with (
            jax.enable_x64(True),
            jax.numpy_dtype_promotion("strict"),
            jax.numpy_rank_promotion("raise"),
        ):
            x_bf16 = jnp.array([1.0, 2.0], dtype=jnp.bfloat16)
            x_f32 = jnp.array([3.0, 4.0], dtype=jnp.float32)

            # Explicit override casts all non-None entries without touching already-matching ones.
            a_ov, b_ov, c_ov = promote_dtype((x_bf16, x_f32, None), dtype=jnp.bfloat16)
            assert a_ov is x_bf16
            assert b_ov.dtype == jnp.bfloat16
            assert c_ov is None

            # Default inferred promotion preserves identity on already-target arrays.
            a_inf, b_inf = promote_dtype((x_bf16, x_f32))
            assert a_inf.dtype == jnp.float32
            assert b_inf is x_f32

            # Empty and all-None tuples pass through cleanly when dtype is None or valid.
            assert promote_dtype(()) == ()
            assert promote_dtype((None, None)) == (None, None)
            assert promote_dtype((None, None), dtype=jnp.float32) == (None, None)

            # Non-inexact explicit dtype raises when inexact=True and succeeds when inexact=False.
            with pytest.raises(ValueError, match="Dtype must be inexact"):
                promote_dtype((x_f32,), dtype=jnp.int32, inexact=True)
            with pytest.raises(ValueError, match="Dtype must be inexact"):
                promote_dtype((None,), dtype=jnp.int32, inexact=True)
            (i_out,) = promote_dtype(
                (np.array([1, 2], dtype=np.int32),), dtype=jnp.int32, inexact=False
            )
            assert isinstance(i_out, jax.Array)
            assert i_out.dtype == jnp.int32

            # Python scalars and NumPy arrays promote cleanly to strong JAX arrays.
            s_out, n_out = promote_dtype((1, np.array([2.0], dtype=np.float32)))
            assert isinstance(s_out, jax.Array)
            assert isinstance(n_out, jax.Array)
            assert s_out.dtype == jnp.float32
            assert not s_out.weak_type
            assert n_out.dtype == jnp.float32
            (lone_scalar,) = promote_dtype((1.0,))
            assert isinstance(lone_scalar, jax.Array)
            assert lone_scalar.dtype == jnp.float64
            assert not lone_scalar.weak_type

    def test_flax_nnx_linear_and_conv_under_strict_promotion(self) -> None:
        """Satisfies ``PromoteDtypeFn`` for strict mixed-dtype ``nnx.Linear`` and ``nnx.Conv``."""
        promote_fn: PromoteDtypeFn = promote_dtype
        with (
            jax.enable_x64(True),
            jax.numpy_dtype_promotion("strict"),
            jax.numpy_rank_promotion("raise"),
            jax.debug_nans(True),
            jax.debug_infs(True),
        ):
            # Positive control: Flax's default promote_dtype fails on mixed dtypes under strict.
            default_linear = nnx.Linear(4, 3, rngs=nnx.Rngs(0))
            x_bf16 = jnp.ones((2, 5, 4), dtype=jnp.bfloat16)
            x_f64 = jnp.ones((2, 5, 4), dtype=jnp.float64)
            with pytest.raises(jax.dtypes.TypePromotionError):
                default_linear(x_bf16)
            with pytest.raises(jax.dtypes.TypePromotionError):
                default_linear(x_f64)

            strict_linear = nnx.Linear(4, 3, promote_dtype=promote_fn, rngs=nnx.Rngs(0))
            strict_conv = nnx.Conv(
                3, 2, kernel_size=(3,), promote_dtype=promote_fn, rngs=nnx.Rngs(1)
            )

            @nnx.jit
            def forward_loss(lin: nnx.Linear, conv: nnx.Conv, x_in: jax.Array) -> jax.Array:
                return jnp.sum(conv(lin(x_in)) ** 2)

            for x_in, expected_dtype in (
                (x_bf16, jnp.float32),
                (jnp.ones((2, 5, 4), dtype=jnp.float32), jnp.float32),
                (x_f64, jnp.float64),
            ):
                val, grad_x = nnx.value_and_grad(forward_loss, argnums=2)(
                    strict_linear, strict_conv, x_in
                )
                assert val.dtype == expected_dtype
                assert grad_x.dtype == x_in.dtype
                assert bool(jnp.isfinite(val))
                assert bool(jnp.all(jnp.isfinite(grad_x)))
