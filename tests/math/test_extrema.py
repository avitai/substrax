"""Tests for position-based extrema ``safe_min`` and ``safe_max`` in ``substrax.math``."""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from substrax.math import pow2_divisor, safe_max, safe_min, scaled_norm
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number
from substrax.testing.jaxpr import (
    assert_no_minmax_equality_gradients,
    find_minmax_equality_gradients,
)


def _chamfer_loss(
    min_fn: Callable[..., jax.Array],
    x: jax.Array,
    y: jax.Array,
) -> jax.Array:
    """Symmetric Chamfer distance on squared pairwise distances between 3D point sets."""
    diff = x[:, None, :] - y[None, :, :]
    sq_dist = jnp.sum(diff * diff, axis=-1)
    return jnp.mean(min_fn(sq_dist, axis=1)) + jnp.mean(min_fn(sq_dist, axis=0))


def _max_pairwise_loss(
    max_fn: Callable[..., jax.Array],
    x: jax.Array,
    y: jax.Array,
) -> jax.Array:
    """Directed Hausdorff-style max of row-wise maxima over squared distances."""
    diff = x[:, None, :] - y[None, :, :]
    sq_dist = jnp.sum(diff * diff, axis=-1)
    return max_fn(max_fn(sq_dist, axis=1), axis=0)


def _draw_point_pair(
    n: int,
    *,
    seed: int,
) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    """Draw float32 point sets and their exact float64 twins for reference comparison."""
    rng = np.random.default_rng(seed)
    x32 = rng.standard_normal((n, 3)).astype(np.float32)
    y32 = rng.standard_normal((n, 3)).astype(np.float32)
    return (
        (jnp.asarray(x32, dtype=jnp.float32), jnp.asarray(y32, dtype=jnp.float32)),
        (jnp.asarray(x32, dtype=jnp.float64), jnp.asarray(y32, dtype=jnp.float64)),
    )


def _assert_same_array(actual: jax.Array, expected: jax.Array) -> None:
    """Assert exact value, shape, dtype, and NaN-location equality.

    Position selection (``argmin``/``argmax`` followed by ``take_along_axis``) performs
    no floating-point arithmetic, so results match ``jnp.min``/``jnp.max`` identically.
    """
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    actual_np = np.asarray(actual)
    expected_np = np.asarray(expected)
    if jnp.issubdtype(expected.dtype, jnp.floating):
        nan_mask = np.asarray(jnp.isnan(expected))
        np.testing.assert_array_equal(np.asarray(jnp.isnan(actual)), nan_mask)
        np.testing.assert_array_equal(actual_np[~nan_mask], expected_np[~nan_mask])
    else:
        np.testing.assert_array_equal(actual_np, expected_np)


class TestJaxprContracts:
    """Verify the jaxpr check flags jnp.min/max and passes safe_min/safe_max."""

    @pytest.mark.parametrize(
        ("jnp_fn", "safe_fn"),
        [(jnp.min, safe_min), (jnp.max, safe_max)],
        ids=["min", "max"],
    )
    def test_jaxpr_check_reports_jnp_and_accepts_safe(
        self,
        jnp_fn: Callable[..., jax.Array],
        safe_fn: Callable[..., jax.Array],
    ) -> None:
        x = jnp.array([[1.5, -2.0, 0.5, 3.0], [-0.25, 4.0, 2.5, -1.0]], dtype=jnp.float32)

        def raw_loss(z: jax.Array) -> jax.Array:
            return jnp.sum(jnp_fn(z * z + 1.0, axis=-1))

        def safe_loss(z: jax.Array) -> jax.Array:
            return jnp.sum(safe_fn(z * z + 1.0, axis=-1))

        assert find_minmax_equality_gradients(jax.make_jaxpr(jax.grad(raw_loss))(x))
        assert find_minmax_equality_gradients(jax.make_jaxpr(jax.grad(jax.jit(raw_loss)))(x))
        assert find_minmax_equality_gradients(jax.make_jaxpr(jax.jacfwd(jax.jit(raw_loss)))(x))

        assert find_minmax_equality_gradients(jax.make_jaxpr(jax.grad(safe_loss))(x)) == []
        assert find_minmax_equality_gradients(jax.make_jaxpr(jax.grad(jax.jit(safe_loss)))(x)) == []
        assert (
            find_minmax_equality_gradients(jax.make_jaxpr(jax.jacfwd(jax.jit(safe_loss)))(x)) == []
        )
        assert_no_minmax_equality_gradients(safe_loss, x, what=safe_fn.__name__)

        with pytest.raises(AssertionError, match="raw_loss"):
            assert_no_minmax_equality_gradients(raw_loss, x, what="raw_loss")

    def test_stop_gradient_scaling_maxima_are_not_reported(self) -> None:
        x = jnp.array([[1.0, -3.0, 2.0], [0.5, 4.0, -1.5]], dtype=jnp.float32)

        def via_scaled_norm(z: jax.Array) -> jax.Array:
            return jnp.sum(scaled_norm(z * z + 1.0, axis=-1))

        def via_pow2_divisor(z: jax.Array) -> jax.Array:
            scale = jnp.max(jnp.abs(z * z + 1.0), axis=-1, keepdims=True)
            return jnp.sum((z / pow2_divisor(scale)) ** 2)

        assert_no_minmax_equality_gradients(via_scaled_norm, x, what="scaled_norm")
        assert_no_minmax_equality_gradients(via_pow2_divisor, x, what="pow2_divisor")


class TestValueParity:
    """Verify safe_min and safe_max match jnp.min and jnp.max across dtypes and edge cases."""

    @pytest.mark.parametrize(
        "dtype",
        [jnp.float32, jnp.bfloat16, jnp.float16, jnp.int32, jnp.bool_],
    )
    @pytest.mark.parametrize(
        ("axis", "keepdims"),
        [
            (None, False),
            (None, True),
            (0, False),
            (0, True),
            (1, False),
            (1, True),
            (-1, False),
            (-2, True),
            ((0, 2), False),
            ((0, 2), True),
            ((-1, 0), False),
            ((-1, 0), True),
            ((0, 1, 2), False),
            ((0, 1, 2), True),
            ((), False),
            ((), True),
        ],
    )
    def test_matches_jnp_across_dtypes_axes_and_keepdims(
        self,
        dtype: jnp.dtype,
        axis: int | tuple[int, ...] | None,
        keepdims: bool,
    ) -> None:
        rng = np.random.default_rng(42)
        if dtype == jnp.bool_:
            raw = rng.integers(0, 2, size=(2, 3, 4)).astype(np.bool_)
        elif jnp.issubdtype(dtype, jnp.integer):
            raw = rng.integers(-10, 10, size=(2, 3, 4)).astype(np.int32)
        else:
            raw = rng.standard_normal((2, 3, 4))
        arr = jnp.asarray(raw, dtype=dtype)

        _assert_same_array(safe_min(arr, axis, keepdims), jnp.min(arr, axis, keepdims=keepdims))
        _assert_same_array(safe_max(arr, axis, keepdims), jnp.max(arr, axis, keepdims=keepdims))
        _assert_same_array(
            safe_min(arr, axis=axis, keepdims=keepdims),
            jnp.min(arr, axis=axis, keepdims=keepdims),
        )
        _assert_same_array(
            safe_max(arr, axis=axis, keepdims=keepdims),
            jnp.max(arr, axis=axis, keepdims=keepdims),
        )

    @pytest.mark.x64
    def test_matches_jnp_in_float64(self) -> None:
        rng = np.random.default_rng(7)
        arr = jnp.asarray(rng.standard_normal((3, 4, 5)), dtype=jnp.float64)
        for axis in (None, 0, -1, (0, 2), ()):
            for keepdims in (False, True):
                _assert_same_array(
                    safe_min(arr, axis=axis, keepdims=keepdims),
                    jnp.min(arr, axis=axis, keepdims=keepdims),
                )
                _assert_same_array(
                    safe_max(arr, axis=axis, keepdims=keepdims),
                    jnp.max(arr, axis=axis, keepdims=keepdims),
                )

    @pytest.mark.parametrize("keepdims", [False, True])
    @pytest.mark.parametrize("axis", [None, ()])
    def test_scalar_zero_dim_inputs(self, axis: tuple[int, ...] | None, keepdims: bool) -> None:
        scalar = jnp.float32(-2.5)
        _assert_same_array(
            safe_min(scalar, axis=axis, keepdims=keepdims),
            jnp.min(scalar, axis=axis, keepdims=keepdims),
        )
        _assert_same_array(
            safe_max(scalar, axis=axis, keepdims=keepdims),
            jnp.max(scalar, axis=axis, keepdims=keepdims),
        )
        # Python scalar input is accepted as ArrayLike.
        _assert_same_array(safe_min(3.5), jnp.min(jnp.asarray(3.5)))
        _assert_same_array(safe_max(3.5), jnp.max(jnp.asarray(3.5)))

    @pytest.mark.parametrize(
        "values",
        [
            [float("nan"), 1.0, -2.0],
            [1.0, float("nan"), -2.0],
            [1.0, -2.0, float("nan")],
            [float("nan"), float("nan"), float("nan")],
            [float("-inf"), float("nan"), float("inf")],
            [float("-inf"), 0.0, float("inf")],
            [2.0, 2.0, 2.0],
            [-0.0, 0.0, -0.0],
        ],
        ids=[
            "nan_start",
            "nan_mid",
            "nan_end",
            "all_nan",
            "nan_with_infs",
            "infs",
            "all_tied",
            "signed_zeros",
        ],
    )
    def test_special_values_match_jnp(self, values: list[float]) -> None:
        for dtype in (jnp.float32, jnp.bfloat16):
            arr = jnp.array(values, dtype=dtype)
            _assert_same_array(safe_min(arr), jnp.min(arr))
            _assert_same_array(safe_max(arr), jnp.max(arr))
            _assert_same_array(jax.jit(safe_min)(arr), jnp.min(arr))
            _assert_same_array(jax.jit(safe_max)(arr), jnp.max(arr))

    def test_list_axis_matches_tuple_axis(self) -> None:
        arr = jnp.arange(24, dtype=jnp.float32).reshape(2, 3, 4)
        _assert_same_array(safe_min(arr, axis=[0, 2]), jnp.min(arr, axis=(0, 2)))
        _assert_same_array(
            safe_max(arr, axis=[0, 2], keepdims=True),
            jnp.max(arr, axis=(0, 2), keepdims=True),
        )

    @pytest.mark.parametrize(
        "axis",
        [
            np.int64(0),
            np.int32(-1),
            (np.int64(0),),
            (np.int64(-1), np.int32(0)),
        ],
        ids=["int64_scalar", "int32_neg", "int64_tuple", "mixed_tuple"],
    )
    @pytest.mark.parametrize("keepdims", [False, True])
    def test_numpy_integer_axes_match_jnp(
        self,
        axis: np.integer | tuple[np.integer, ...],
        keepdims: bool,
    ) -> None:
        rng = np.random.default_rng(13)
        arr = jnp.asarray(rng.standard_normal((2, 3, 4)), dtype=jnp.float32)
        _assert_same_array(
            safe_min(arr, axis=axis, keepdims=keepdims),
            jnp.min(arr, axis=axis, keepdims=keepdims),  # type: ignore[arg-type]
        )
        _assert_same_array(
            safe_max(arr, axis=axis, keepdims=keepdims),
            jnp.max(arr, axis=axis, keepdims=keepdims),  # type: ignore[arg-type]
        )

    def test_zero_size_non_reduced_axis_preserves_shape(self) -> None:
        empty = jnp.empty((0, 3), dtype=jnp.float32)
        for keepdims in (False, True):
            _assert_same_array(
                safe_min(empty, axis=1, keepdims=keepdims),
                jnp.min(empty, axis=1, keepdims=keepdims),
            )
            _assert_same_array(
                safe_max(empty, axis=1, keepdims=keepdims),
                jnp.max(empty, axis=1, keepdims=keepdims),
            )

    @pytest.mark.parametrize("fn", [safe_min, safe_max], ids=["safe_min", "safe_max"])
    def test_validation_errors(self, fn: Callable[..., jax.Array]) -> None:
        with pytest.raises(ValueError, match="zero-size"):
            fn(jnp.empty((0,), dtype=jnp.float32))
        with pytest.raises(ValueError, match="zero-size"):
            fn(jnp.empty((0, 3), dtype=jnp.float32), axis=0)
        with pytest.raises(ValueError, match="zero-size"):
            fn(jnp.empty((2, 0, 3), dtype=jnp.float32), axis=(0, 1))
        with pytest.raises(ValueError, match="out of bounds"):
            fn(jnp.ones((2, 3), dtype=jnp.float32), axis=2)
        with pytest.raises(ValueError, match="out of bounds"):
            fn(jnp.ones((2, 3), dtype=jnp.float32), axis=-3)
        with pytest.raises(ValueError, match="out of bounds"):
            fn(jnp.float32(1.0), axis=0)
        with pytest.raises(ValueError, match="repeated axis"):
            fn(jnp.ones((2, 3), dtype=jnp.float32), axis=(0, 0))
        with pytest.raises(ValueError, match="repeated axis"):
            fn(jnp.ones((2, 3), dtype=jnp.float32), axis=(1, -1))
        with pytest.raises(TypeError, match="complex"):
            fn(jnp.array([1.0 + 2.0j, 3.0 + 0.0j], dtype=jnp.complex64))
        with pytest.raises(TypeError):
            fn(jnp.ones((2, 3), dtype=jnp.float32), axis=1.5)  # type: ignore[arg-type]


class TestGradientsAndTransforms:
    """Verify gradients match float64 reference across transforms and tie-breaking rules."""

    @pytest.mark.x64
    @pytest.mark.parametrize("n", [16, 32, 48, 64, 128])
    @pytest.mark.parametrize("seed", [0, 1])
    def test_chamfer_grad_transforms_match_float64_reference(self, n: int, seed: int) -> None:
        """Check all nine AD/transform compositions from substrax#212 against float64.

        Note: on hosts without a CUDA-enabled jaxlib this exercises CPU execution while
        ``TestJaxprContracts`` proves no equality-based ``reduce_min``/``reduce_max``
        gradient reaches XLA on any backend.
        """
        (x32, y32), (x64, y64) = _draw_point_pair(n, seed=seed)

        def loss_safe(a: jax.Array, b: jax.Array) -> jax.Array:
            return _chamfer_loss(safe_min, a, b)

        def loss_ref(a: jax.Array, b: jax.Array) -> jax.Array:
            return _chamfer_loss(jnp.min, a, b)

        ref_grad_fn = jax.grad(loss_ref, argnums=(0, 1))
        ref_grad = ref_grad_fn(x64, y64)
        kappa = mixed_condition_number(ref_grad_fn, x64, y64)

        def scan_checkpoint_loss(a: jax.Array, b: jax.Array) -> jax.Array:
            step = jax.checkpoint(lambda carry, _: (carry + loss_safe(a, b), None))
            total, _ = jax.lax.scan(step, jnp.zeros((), dtype=a.dtype), None, length=2)
            return 0.5 * total

        transforms: dict[str, Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]] = {
            "eager_grad": jax.grad(loss_safe, argnums=(0, 1)),
            "grad(jit)": jax.grad(jax.jit(loss_safe), argnums=(0, 1)),
            "jit(grad)": jax.jit(jax.grad(loss_safe, argnums=(0, 1))),
            "jacfwd(jit)": jax.jacfwd(jax.jit(loss_safe), argnums=(0, 1)),
            "grad(checkpoint)": jax.grad(jax.checkpoint(loss_safe), argnums=(0, 1)),
            "jit(grad(checkpoint))": jax.jit(jax.grad(jax.checkpoint(loss_safe), argnums=(0, 1))),
            "grad(jit(checkpoint))": jax.grad(jax.jit(jax.checkpoint(loss_safe)), argnums=(0, 1)),
            "grad(scan(checkpoint))": jax.grad(scan_checkpoint_loss, argnums=(0, 1)),
        }

        for label, grad_fn in transforms.items():
            actual = grad_fn(x32, y32)
            assert_forward_error(
                actual,
                ref_grad,
                condition=kappa,
                what=f"chamfer {label} n={n} seed={seed}",
            )

        # jit(vmap(grad)) over a batch of 2 point-cloud pairs.
        (x32_b, y32_b), (x64_b, y64_b) = _draw_point_pair(n, seed=seed + 100)
        xs32 = jnp.stack([x32, x32_b])
        ys32 = jnp.stack([y32, y32_b])
        xs64 = jnp.stack([x64, x64_b])
        ys64 = jnp.stack([y64, y64_b])
        vmap_ref_fn = jax.vmap(jax.grad(loss_ref, argnums=(0, 1)))
        vmap_ref = vmap_ref_fn(xs64, ys64)
        vmap_kappa = mixed_condition_number(vmap_ref_fn, xs64, ys64)
        vmap_actual = jax.jit(jax.vmap(jax.grad(loss_safe, argnums=(0, 1))))(xs32, ys32)
        assert_forward_error(
            vmap_actual,
            vmap_ref,
            condition=vmap_kappa,
            what=f"chamfer jit(vmap(grad)) n={n} seed={seed}",
        )

    @pytest.mark.x64
    def test_safe_max_grad_matches_float64_reference(self) -> None:
        (x32, y32), (x64, y64) = _draw_point_pair(32, seed=9)

        def ref_loss(a: jax.Array, b: jax.Array) -> jax.Array:
            return _max_pairwise_loss(jnp.max, a, b)

        def safe_loss(a: jax.Array, b: jax.Array) -> jax.Array:
            return _max_pairwise_loss(safe_max, a, b)

        ref_grad_fn = jax.grad(ref_loss, argnums=(0, 1))
        ref_grad = ref_grad_fn(x64, y64)
        kappa = mixed_condition_number(ref_grad_fn, x64, y64)
        for label, grad_fn in (
            ("grad(jit)", jax.grad(jax.jit(safe_loss), argnums=(0, 1))),
            ("jacfwd(jit)", jax.jacfwd(jax.jit(safe_loss), argnums=(0, 1))),
        ):
            assert_forward_error(
                grad_fn(x32, y32),
                ref_grad,
                condition=kappa,
                what=f"safe_max {label}",
            )

    def test_ties_send_subgradient_to_first_extremum(self) -> None:
        """At ties, gradient goes to the first extremum (matching gradient_convention='first')."""
        x = jnp.array([[3.0, 1.0, 1.0, 2.0], [4.0, 4.0, 2.0, 2.0]], dtype=jnp.float32)

        g_min = jax.grad(lambda z: jnp.sum(safe_min(z, axis=1)))(x)
        expected_min = jnp.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=jnp.float32)
        np.testing.assert_array_equal(np.asarray(g_min), np.asarray(expected_min))

        g_max = jax.grad(lambda z: jnp.sum(safe_max(z, axis=1)))(x)
        expected_max = jnp.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=jnp.float32)
        np.testing.assert_array_equal(np.asarray(g_max), np.asarray(expected_max))

        # Multi-axis tuple reduction tie-breaking selects first element in row-major order,
        # even when axes are supplied out of order or as NumPy integers.
        t = jnp.array(
            [[[5.0, 1.0], [2.0, 1.0]], [[1.0, 3.0], [1.0, 5.0]]],
            dtype=jnp.float32,
        )
        expected_multi = jnp.array(
            [[[0.0, 1.0], [0.0, 1.0]], [[0.0, 0.0], [0.0, 0.0]]],
            dtype=jnp.float32,
        )
        for axes in ((0, 2), (np.int64(-1), np.int32(0))):
            g_multi = jax.grad(lambda z, _ax=axes: jnp.sum(safe_min(z, axis=_ax)))(t)
            np.testing.assert_array_equal(np.asarray(g_multi), np.asarray(expected_multi))

    def test_scalar_and_empty_axis_gradients(self) -> None:
        s = jnp.float32(2.0)
        assert float(jax.grad(safe_min)(s)) == 1.0
        assert float(jax.grad(safe_max)(s)) == 1.0

        arr = jnp.array([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float32)
        np.testing.assert_array_equal(
            np.asarray(jax.grad(lambda z: jnp.sum(safe_min(z, axis=())))(arr)),
            np.ones((2, 2), dtype=np.float32),
        )

    def test_strict_dtype_promotion_and_debug_nans(self) -> None:
        x = jnp.array([[1.0, -2.0, 3.0], [4.0, 0.5, -1.5]], dtype=jnp.float32)
        with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True):
            for fn in (safe_min, safe_max):

                def loss(z: jax.Array, _fn: Callable[..., jax.Array] = fn) -> jax.Array:
                    return jnp.sum(_fn(z * z + 1.0, axis=-1))

                g = jax.grad(jax.jit(loss))(x)
                assert bool(jnp.all(jnp.isfinite(g)))
