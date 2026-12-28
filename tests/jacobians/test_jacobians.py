"""Tests for ``block_jacobian`` and ``materialize_linear_map``.

The values are dyadic and the residuals polynomial, so every derivative is computed without
rounding in either precision, whichever order the modes accumulate in, and the blockwise,
chunked and reference Jacobians must be equal exactly. Memory is checked structurally on the
traced program (no compilation): with ``batch_size`` no intermediate may scale with the number
of blocks or columns the build maps over.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any, cast, Literal

import jax
import jax.core
import jax.extend.core
import jax.numpy as jnp
import numpy as np
import pytest

from substrax.jacobians import block_jacobian, JacobianMode, materialize_linear_map


_DTYPES = (jnp.float32, jnp.float64)
_MODES: list[JacobianMode] = ["auto", "forward", "reverse"]
_BATCH_SIZES: list[int | None] = [None, 1, 3, 8]


@pytest.fixture(params=_DTYPES, ids=lambda d: jnp.dtype(d).name)
def dtype(request: pytest.FixtureRequest) -> Iterator[Any]:
    """Each test runs in float32 and in float64."""
    with jax.enable_x64(request.param == jnp.float64):
        yield request.param


def _cubic(theta: jax.Array, x: jax.Array) -> jax.Array:
    """``u(x) = t0 x^3 + t1 x^2 + t2 x``, the inner function whose derivative a block nests."""
    return theta[0] * x**3 + theta[1] * x**2 + theta[2] * x


def _point_residual(theta: jax.Array, point: tuple[jax.Array, jax.Array]) -> jax.Array:
    """Two residuals of one point: ``u''(x) - f`` and ``x u(x)``, a nested second derivative."""
    x, f = point
    second = jax.grad(jax.grad(_cubic, argnums=1), argnums=1)(theta, x)
    return jnp.stack([second - f, x * _cubic(theta, x)])


def _problem(dtype: Any, n_points: int = 8) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
    theta = jnp.asarray([0.5, -1.25, 2.0, 0.75], dtype=dtype)
    x = jnp.asarray(np.arange(1, n_points + 1) * 0.25, dtype=dtype)
    f = jnp.asarray(np.arange(n_points) * -0.5, dtype=dtype)
    return theta, (x, f)


def _stacked(theta: jax.Array, points: tuple[jax.Array, jax.Array]) -> jax.Array:
    return jax.vmap(_point_residual, in_axes=(None, 0))(theta, points).reshape(-1)


def _reference(theta: jax.Array, points: tuple[jax.Array, jax.Array]) -> jax.Array:
    """The whole Jacobian by ``jax.jacfwd`` of the stacked residual, as (blocks, k, n)."""
    n_points = points[0].shape[0]
    return jax.jacfwd(_stacked)(theta, points).reshape(n_points, 2, theta.shape[0])


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize("batch_size", _BATCH_SIZES)
def test_block_jacobian_equals_the_whole_jacobian(
    dtype: Any, mode: JacobianMode, batch_size: int | None
) -> None:
    """Every mode and batch size reproduces the stacked residual's Jacobian exactly."""
    theta, points = _problem(dtype)
    got = block_jacobian(_point_residual, theta, points, mode=mode, batch_size=batch_size)
    want = _reference(theta, points)
    assert got.shape == want.shape
    assert got.dtype == want.dtype
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def test_auto_mode_follows_the_block_shape(dtype: Any) -> None:
    """``auto`` is reverse mode for a wide block (k < n) and forward mode otherwise (jaxls)."""
    theta, points = _problem(dtype)

    def traced(fn: Callable[..., jax.Array], theta: jax.Array, mode: JacobianMode) -> str:
        return str(jax.make_jaxpr(lambda t: block_jacobian(fn, t, points, mode=mode))(theta))

    assert traced(_point_residual, theta, "auto") == traced(_point_residual, theta, "reverse")
    assert traced(_point_residual, theta, "auto") != traced(_point_residual, theta, "forward")
    narrow = theta[:2]

    def tall(t: jax.Array, point: tuple[jax.Array, jax.Array]) -> jax.Array:
        return _point_residual(jnp.concatenate([t, t]), point)

    assert traced(tall, narrow, "auto") == traced(tall, narrow, "forward")


@pytest.mark.parametrize("batch_size", [None, 3])
def test_block_jacobian_under_jit_vmap_grad_and_jvp(dtype: Any, batch_size: int | None) -> None:
    """Compiled, batched over problems and differentiated both ways, it equals the reference."""
    theta, points = _problem(dtype)

    def build(t: jax.Array) -> jax.Array:
        return block_jacobian(_point_residual, t, points, batch_size=batch_size)

    def reference(t: jax.Array) -> jax.Array:
        return _reference(t, points)

    np.testing.assert_array_equal(np.asarray(jax.jit(build)(theta)), np.asarray(reference(theta)))
    thetas = jnp.stack([theta, 2 * theta, -theta])
    np.testing.assert_array_equal(
        np.asarray(jax.vmap(build)(thetas)), np.asarray(jax.vmap(reference)(thetas))
    )

    def squared(build_fn: Callable[[jax.Array], jax.Array]) -> Callable[[jax.Array], jax.Array]:
        return lambda t: jnp.sum(build_fn(t) ** 2)

    np.testing.assert_array_equal(
        np.asarray(jax.grad(squared(build))(theta)),
        np.asarray(jax.grad(squared(reference))(theta)),
    )
    tangent = jnp.asarray([1.0, 0.5, -0.25, 2.0], dtype=dtype)
    _, got = jax.jvp(build, (theta,), (tangent,))
    _, want = jax.jvp(reference, (theta,), (tangent,))
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


@pytest.mark.parametrize("batch_size", _BATCH_SIZES)
def test_materialize_linear_map_equals_the_matrix(dtype: Any, batch_size: int | None) -> None:
    """Column j is the map applied to the j-th basis vector, exactly, chunked or not."""
    matrix = jnp.asarray(np.arange(35).reshape(5, 7) * 0.25 - 4.0, dtype=dtype)
    got = materialize_linear_map(lambda v: matrix @ v, 7, dtype, batch_size=batch_size)
    assert got.dtype == matrix.dtype
    np.testing.assert_array_equal(np.asarray(got), np.asarray(matrix))


def test_materialize_linear_map_of_a_linearized_residual(dtype: Any) -> None:
    """The materialized linearization of the stacked residual is its forward-mode Jacobian."""
    theta, points = _problem(dtype)
    _, lin = jax.linearize(lambda t: _stacked(t, points), theta)
    got = materialize_linear_map(lin, theta.shape[0], dtype, batch_size=3)
    want = jax.jacfwd(_stacked)(theta, points)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


@pytest.mark.parametrize("batch_size", [None, 2])
def test_materialize_linear_map_under_jit_vmap_grad_and_jvp(
    dtype: Any, batch_size: int | None
) -> None:
    """The materialized map is compiled, batched and differentiated like the matrix itself."""
    base = jnp.asarray(np.arange(12).reshape(3, 4) * 0.5 - 2.0, dtype=dtype)

    def build(scale: jax.Array) -> jax.Array:
        return materialize_linear_map(lambda v: (scale * base) @ v, 4, dtype, batch_size=batch_size)

    scale = jnp.asarray(1.5, dtype=dtype)
    np.testing.assert_array_equal(np.asarray(jax.jit(build)(scale)), np.asarray(scale * base))
    scales = jnp.asarray([0.5, 2.0, -1.0], dtype=dtype)
    np.testing.assert_array_equal(
        np.asarray(jax.vmap(build)(scales)), np.asarray(scales[:, None, None] * base)
    )
    assert jax.grad(lambda s: jnp.sum(build(s)))(scale) == jnp.sum(base)
    _, tangent_out = jax.jvp(build, (scale,), (jnp.asarray(1.0, dtype=dtype),))
    np.testing.assert_array_equal(np.asarray(tangent_out), np.asarray(base))


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (
            lambda t, p: block_jacobian(_point_residual, t, p, mode=cast("JacobianMode", "up")),
            "mode",
        ),
        (lambda t, p: block_jacobian(_point_residual, t, p, batch_size=0), "batch_size"),
        (lambda t, p: block_jacobian(_point_residual, t[None], p), "one-dimensional"),
        (lambda t, p: block_jacobian(lambda th, _pt: th @ th, t, p), "one-dimensional"),
        (lambda t, _p: block_jacobian(_point_residual, t, ()), "leading block axis"),
        (lambda t, p: block_jacobian(_point_residual, t, (p[0][0], p[1])), "leading block axis"),
        (lambda t, p: block_jacobian(_point_residual, t, (p[0], p[1][:3])), "same, non-zero"),
        (lambda t, p: block_jacobian(_point_residual, t, (p[0][:0], p[1][:0])), "same, non-zero"),
        (
            lambda t, _p: materialize_linear_map(lambda v: v, 4, t.dtype, batch_size=-1),
            "batch_size",
        ),
        (lambda t, _p: materialize_linear_map(lambda v: v, 0, t.dtype), "size"),
        (lambda t, _p: materialize_linear_map(lambda v: v @ v, 4, t.dtype), "one-dimensional"),
    ],
)
def test_invalid_arguments_are_refused(call: Callable[..., Any], match: str) -> None:
    """Arguments outside the contract raise ``ValueError`` before anything is traced."""
    theta, points = _problem(jnp.float32)
    with pytest.raises(ValueError, match=match):
        call(theta, points)


def test_pep357_and_type_validation_for_jacobian_sizes() -> None:
    """``batch_size`` and ``size`` accept PEP 357 ints eagerly/under jit and reject bool/float."""
    theta, points = _problem(jnp.float32)
    matrix = jnp.arange(12, dtype=jnp.float32).reshape(3, 4)

    ref_mat = materialize_linear_map(lambda v: matrix @ v, 4, jnp.float32, batch_size=2)
    ref_blk = block_jacobian(_point_residual, theta, points, batch_size=2)

    for scalar_batch, scalar_size in ((np.int64(2), np.int64(4)), (jnp.int32(2), jnp.int32(4))):
        eager_mat = materialize_linear_map(
            lambda v: matrix @ v,
            scalar_size,  # type: ignore[arg-type]
            jnp.float32,
            batch_size=scalar_batch,  # type: ignore[arg-type]
        )
        np.testing.assert_array_equal(np.asarray(eager_mat), np.asarray(ref_mat))

        jit_mat = jax.jit(
            lambda m, sz=scalar_size, bs=scalar_batch: materialize_linear_map(
                lambda v: m @ v,
                sz,  # type: ignore[arg-type]
                jnp.float32,
                batch_size=bs,  # type: ignore[arg-type]
            )
        )(matrix)
        np.testing.assert_array_equal(np.asarray(jit_mat), np.asarray(ref_mat))

        eager_blk = block_jacobian(
            _point_residual,
            theta,
            points,
            batch_size=scalar_batch,  # type: ignore[arg-type]
        )
        np.testing.assert_array_equal(np.asarray(eager_blk), np.asarray(ref_blk))

        jit_blk = jax.jit(
            lambda th, pts, bs=scalar_batch: block_jacobian(
                _point_residual,
                th,
                pts,
                batch_size=bs,  # type: ignore[arg-type]
            )
        )(theta, points)
        np.testing.assert_array_equal(np.asarray(jit_blk), np.asarray(ref_blk))

    for bad_type in (True, False, 2.5):
        with pytest.raises(TypeError, match="batch_size"):
            materialize_linear_map(
                lambda v: v,
                4,
                jnp.float32,
                batch_size=bad_type,  # type: ignore[arg-type]
            )
        with pytest.raises(TypeError, match="batch_size"):
            block_jacobian(
                _point_residual,
                theta,
                points,
                batch_size=bad_type,  # type: ignore[arg-type]
            )
        with pytest.raises(TypeError, match="size"):
            materialize_linear_map(
                lambda v: v,
                bad_type,  # type: ignore[arg-type]
                jnp.float32,
            )


# Structural memory checks. ``with batch_size, no intermediate may scale with what is mapped``.


def _largest_intermediate(fn: Callable[..., Any], *args: Any) -> int:
    """Element count of the largest value any equation of ``fn``'s jaxpr produces, recursively."""

    def walk(jaxpr: jax.extend.core.Jaxpr) -> Iterator[int]:
        for eqn in jaxpr.eqns:
            for var in eqn.outvars:
                aval = var.aval
                assert isinstance(aval, jax.core.ShapedArray), aval  # every value here is an array
                yield int(np.prod(aval.shape))
            for param in eqn.params.values():
                for sub in param if isinstance(param, tuple | list) else (param,):
                    if isinstance(sub, jax.extend.core.Jaxpr):
                        yield from walk(sub.jaxpr)

    return max(walk(jax.make_jaxpr(fn)(*args).jaxpr))


_WIDTH = 8  # the inner network's width: larger than one block's Jacobian row count k * n


def _network_point(theta: jax.Array, x: jax.Array) -> jax.Array:
    """One point's residual through a hidden layer of width ``_WIDTH``, shifted by ``theta``."""
    hidden = jnp.tanh(jnp.linspace(-1.0, 1.0, _WIDTH, dtype=theta.dtype) * x[0] + theta[0])
    return jnp.stack([jnp.sum(hidden * theta[1]) + theta[2] * theta[3]])


def _network_problem(n_points: int) -> tuple[jax.Array, jax.Array]:
    theta = jnp.asarray([0.5, -1.0, 2.0, 0.25], dtype=jnp.float32)
    points = jnp.linspace(0.0, 1.0, n_points, dtype=jnp.float32)[:, None]
    return theta, points


_POINTS = 512
_CHUNK = 4


def _dense_build(theta: jax.Array, points: jax.Array) -> jax.Array:
    """The defect being fixed: forward mode over every basis vector of the stacked residual."""

    def stacked(t: jax.Array) -> jax.Array:
        return jax.vmap(_network_point, in_axes=(None, 0))(t, points).reshape(-1)

    _, lin = jax.linearize(stacked, theta)
    return jax.vmap(lin, out_axes=-1)(jnp.eye(theta.shape[0], dtype=theta.dtype))


def test_chunked_block_jacobian_holds_one_chunk_of_inner_values() -> None:
    """With ``batch_size`` every intermediate is at most the Jacobian, in the build and its VJP.

    The bound is derived: J holds ``m * k * n`` elements, one chunk's inner values
    ``batch_size * _WIDTH * n`` at most, and ``_WIDTH > k * n`` makes any value spanning all
    ``m`` points with the inner width exceed J. The dense build is the positive control.
    """
    theta, points = _network_problem(_POINTS)
    bound = _POINTS * 1 * theta.shape[0]

    def chunked(t: jax.Array) -> jax.Array:
        return block_jacobian(_network_point, t, points, batch_size=_CHUNK)

    def chunked_loss(t: jax.Array) -> jax.Array:
        return jnp.sum(chunked(t) ** 2)

    assert _largest_intermediate(_dense_build, theta, points) > bound  # the control fails it
    assert _largest_intermediate(chunked, theta) <= bound
    assert _largest_intermediate(jax.grad(chunked_loss), theta) <= bound


def test_chunked_materialize_holds_one_chunk_of_columns() -> None:
    """With ``batch_size`` every intermediate is bounded by one chunk of applications, or by J.

    Applying the map to ``batch_size`` columns at once multiplies each of its intermediates by
    ``batch_size``; the dense build multiplies them by ``n``. The bound is J's size or
    ``batch_size`` times the largest intermediate of one application, whichever is larger.
    """
    n_points, n_params = 64, 16
    theta = jnp.linspace(-1.0, 1.0, n_params, dtype=jnp.float32)
    points = jnp.linspace(0.0, 1.0, n_points, dtype=jnp.float32)[:, None]

    def stacked(t: jax.Array) -> jax.Array:
        return jax.vmap(_network_point, in_axes=(None, 0))(t[:4] * jnp.sum(t), points).reshape(-1)

    _, lin = jax.linearize(stacked, theta)
    one = _largest_intermediate(lin, theta)
    bound = max(n_points * n_params, _CHUNK * one)

    def chunked(t: jax.Array) -> jax.Array:
        _, lin_t = jax.linearize(stacked, t)
        return materialize_linear_map(lin_t, n_params, jnp.float32, batch_size=_CHUNK)

    def dense(t: jax.Array) -> jax.Array:
        _, lin_t = jax.linearize(stacked, t)
        return materialize_linear_map(lin_t, n_params, jnp.float32)

    assert _largest_intermediate(dense, theta) > bound  # the control fails it
    assert _largest_intermediate(chunked, theta) <= bound
    assert _largest_intermediate(jax.grad(lambda t: jnp.sum(chunked(t) ** 2)), theta) <= bound


@pytest.mark.parametrize(
    ("low_dtype", "n_blocks"),
    [
        (jnp.bfloat16, 2048),
        (jnp.float16, 16384),
    ],
)
@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_chunked_block_jacobian_accumulates_narrow_param_grad_in_float32(
    low_dtype: Any, n_blocks: int, mode: Literal["forward", "reverse"]
) -> None:
    """Chunked block_jacobian passes params through shared= so narrow gradients do not stagnate."""
    params = jnp.ones(4, dtype=low_dtype)
    blocks = jnp.ones((n_blocks, 4), dtype=low_dtype)
    half = jnp.asarray(0.5, dtype=low_dtype)

    def _residual(p: jax.Array, b: jax.Array) -> jax.Array:
        return half * (p * p) * b

    def _loss(p: jax.Array, *, batch_size: int | None) -> jax.Array:
        jac = block_jacobian(_residual, p, blocks, mode=mode, batch_size=batch_size)
        return jnp.sum(jac.astype(jnp.float32))

    expected = np.full(4, float(n_blocks), dtype=np.float32)
    with jax.numpy_dtype_promotion("strict"), jax.debug_nans(True), jax.debug_infs(True):
        grad_chunked = jax.jit(jax.grad(lambda p: _loss(p, batch_size=4)))(params)
        grad_unchunked = jax.jit(jax.grad(lambda p: _loss(p, batch_size=None)))(params)
    assert grad_chunked.dtype == low_dtype
    np.testing.assert_array_equal(np.asarray(grad_unchunked, dtype=np.float32), expected)
    np.testing.assert_array_equal(np.asarray(grad_chunked, dtype=np.float32), expected)
