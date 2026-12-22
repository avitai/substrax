"""``check_parameter_gradients`` and ``check_input_gradients`` assert gradient values.

Each checks a module's autodiff gradient against finite differences in float64, forward and
reverse, on a float64 copy split in tree mode, and returns the gradient.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from substrax.nnx_typing import NnxState
from substrax.testing.accuracy import assert_forward_error
from substrax.testing.gradients import check_input_gradients, check_parameter_gradients


_X = np.array([0.5, -1.0, 2.0])
_C = np.array([1.5, -0.25])


class _Affine(nnx.Module):
    """``y = x @ w + b``, with fixed parameters so the gradients have closed forms."""

    def __init__(self) -> None:
        self.w = nnx.Param(jnp.arange(6.0, dtype=jnp.float32).reshape(3, 2) / 10)
        self.b = nnx.Param(jnp.array([0.1, -0.2], dtype=jnp.float32))

    def __call__(self, x: jax.Array) -> jax.Array:
        return x @ self.w[...] + self.b[...]


def _loss_in_parameters(module: _Affine) -> jax.Array:
    return jnp.sum(module(jnp.asarray(_X, dtype=module.w[...].dtype)) * _C)


def _loss_in_input(module: _Affine, x: jax.Array) -> jax.Array:
    return jnp.sum(module(x) * _C)


def _value(state: NnxState, name: str) -> np.ndarray:
    """The array held by the variable ``name`` in ``state``."""
    variable = state[name]
    assert isinstance(variable, nnx.Variable)
    return np.asarray(variable[...])


def test_parameter_gradients_equal_their_closed_form() -> None:
    gradient = check_parameter_gradients(_Affine(), _loss_in_parameters)

    np.testing.assert_allclose(_value(gradient, "w"), np.outer(_X, _C), rtol=1e-12)
    np.testing.assert_allclose(_value(gradient, "b"), _C, rtol=1e-12)


def test_the_input_gradient_equals_its_closed_form() -> None:
    module = _Affine()

    gradient = check_input_gradients(module, _loss_in_input, _X)

    np.testing.assert_allclose(gradient, np.asarray(module.w[...], np.float64) @ _C, rtol=1e-6)


@jax.custom_jvp
def _doubled_tangent(x: jax.Array) -> jax.Array:
    return x


def _doubled_tangent_jvp(
    primals: tuple[jax.Array], tangents: tuple[jax.Array]
) -> tuple[jax.Array, jax.Array]:
    return primals[0], 2.0 * tangents[0]


_doubled_tangent.defjvp(_doubled_tangent_jvp)


@jax.custom_vjp
def _doubled_cotangent(x: jax.Array) -> jax.Array:
    return x


def _identity_forward(x: jax.Array) -> tuple[jax.Array, None]:
    return x, None


def _doubled_backward(_: None, cotangent: jax.Array) -> tuple[jax.Array]:
    return (2.0 * cotangent,)


_doubled_cotangent.defvjp(_identity_forward, _doubled_backward)


def test_a_wrong_gradient_fails_the_check() -> None:
    def loss(module: _Affine) -> jax.Array:
        return jnp.sum(_doubled_tangent(module.w[...]))

    with pytest.raises(AssertionError):
        check_parameter_gradients(_Affine(), loss)


def test_a_wrong_custom_vjp_fails_the_reverse_mode_check() -> None:
    """A ``custom_vjp`` function has no forward mode, so it is checked in reverse mode only."""

    def loss(module: _Affine) -> jax.Array:
        return jnp.sum(_doubled_cotangent(module.w[...]))

    with pytest.raises(AssertionError):
        check_parameter_gradients(_Affine(), loss, modes=("rev",))


def _cubed_by_a_while_loop(value: jax.Array) -> jax.Array:
    """``value ** 3`` through ``lax.while_loop``, which JAX differentiates in forward mode only."""

    def multiply(state: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        count, product = state
        return count + 1, product * value

    start = (jnp.zeros((), jnp.int32), jnp.ones_like(value))
    return jax.lax.while_loop(lambda state: state[0] < 3, multiply, start)[1]


def _forward_only_loss_in_parameters(module: _Affine) -> jax.Array:
    return jnp.sum(_cubed_by_a_while_loop(module.w[...]))


def _forward_only_loss_in_input(module: _Affine, x: jax.Array) -> jax.Array:
    return jnp.sum(_cubed_by_a_while_loop(module(x)) * _C)


def test_a_forward_only_loss_has_no_reverse_mode() -> None:
    """The control for the forward-only tests: JAX itself refuses this loss in reverse mode."""
    with pytest.raises(ValueError, match="Reverse-mode differentiation does not work"):
        check_parameter_gradients(_Affine(), _forward_only_loss_in_parameters, modes=("rev",))


def test_a_forward_only_loss_is_checked_and_its_parameter_gradient_returned() -> None:
    """With ``modes=("fwd",)`` the returned gradient is computed in forward mode too."""
    module = _Affine()

    gradient = check_parameter_gradients(module, _forward_only_loss_in_parameters, modes=("fwd",))

    weights = np.asarray(module.w[...], np.float64)
    np.testing.assert_allclose(_value(gradient, "w"), 3 * weights**2, rtol=1e-12)
    np.testing.assert_array_equal(_value(gradient, "b"), np.zeros(2))


def test_a_forward_only_loss_is_checked_and_its_input_gradient_returned() -> None:
    module = _Affine()

    gradient = check_input_gradients(module, _forward_only_loss_in_input, _X, modes=("fwd",))

    weights = np.asarray(module.w[...], np.float64)
    output = _X @ weights + np.asarray(module.b[...], np.float64)
    np.testing.assert_allclose(gradient, weights @ (3 * output**2 * _C), rtol=1e-12)


def test_the_gradient_returned_in_forward_mode_equals_the_reverse_mode_one() -> None:
    forward = check_parameter_gradients(_Affine(), _loss_in_parameters, modes=("fwd",))
    reverse = check_parameter_gradients(_Affine(), _loss_in_parameters, modes=("rev",))

    for name in ("w", "b"):
        np.testing.assert_allclose(_value(forward, name), _value(reverse, name), rtol=1e-12)
    np.testing.assert_allclose(
        check_input_gradients(_Affine(), _loss_in_input, _X, modes=("fwd",)),
        check_input_gradients(_Affine(), _loss_in_input, _X, modes=("rev",)),
        rtol=1e-12,
    )


def test_an_all_zero_gradient_is_refused_unless_allowed() -> None:
    def loss(module: _Affine) -> jax.Array:
        return jnp.sum(module.w[...] * 0.0)

    with pytest.raises(AssertionError, match="zero"):
        check_parameter_gradients(_Affine(), loss)

    gradient = check_parameter_gradients(_Affine(), loss, allow_zero=True)
    assert not np.any(_value(gradient, "w"))


def test_the_module_keeps_its_own_dtype_and_values() -> None:
    module = _Affine()
    before = np.asarray(module.w[...])

    check_parameter_gradients(module, _loss_in_parameters)

    assert module.w[...].dtype == jnp.float32
    np.testing.assert_array_equal(np.asarray(module.w[...]), before)


class _Keyed(_Affine):
    """An affine module that also holds a random key, as datarax's stochastic operators do."""

    def __init__(self) -> None:
        super().__init__()
        self.key = nnx.RngKey(jax.random.key(0))


def test_a_module_holding_a_key_is_checked_in_its_parameters() -> None:
    gradient = check_parameter_gradients(_Keyed(), _loss_in_parameters)

    np.testing.assert_allclose(_value(gradient, "w"), np.outer(_X, _C), rtol=1e-12)


class _Configured(_Affine):
    """An affine module that also keeps a Python value in a Variable."""

    def __init__(self) -> None:
        super().__init__()
        self.rate = nnx.Variable(0.5)


def test_a_python_value_in_the_state_is_left_as_it_is() -> None:
    gradient = check_parameter_gradients(_Configured(), _loss_in_parameters)

    np.testing.assert_allclose(_value(gradient, "w"), np.outer(_X, _C), rtol=1e-12)


class _Wide(nnx.Module):
    """Two 64-wide layers through ``tanh``: 8,320 parameters with real curvature."""

    def __init__(self, *, rngs: nnx.Rngs) -> None:
        self.first = nnx.Linear(64, 64, rngs=rngs)
        self.second = nnx.Linear(64, 64, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.second(jnp.tanh(self.first(x)))


def test_a_wide_module_with_a_correct_gradient_passes() -> None:
    """The finite-difference step is a length in parameter space, whatever the parameter count.

    An unnormalised random direction has norm about sqrt(8320) = 91 here, so ``check_grads``'
    1e-4 step moved the parameters by about 1e-2 and its truncation error failed a gradient
    autodiff computes exactly.
    """
    module = _Wide(rngs=nnx.Rngs(0))
    x = 3.0 * jnp.linspace(-1.0, 1.0, 4 * 64).reshape(4, 64)

    check_parameter_gradients(
        module, lambda m: jnp.sum(jnp.sin(m(x.astype(m.first.kernel[...].dtype)))), modes=("rev",)
    )


class _Scalar(nnx.Module):
    """One parameter, so the unit direction is the parameter axis and the step is exact."""

    def __init__(self, value: float) -> None:
        self.p = nnx.Param(jnp.array(value, dtype=jnp.float32))


def test_a_correct_gradient_with_strong_curvature_passes() -> None:
    """The step keeps the central difference's truncation error below the tolerance.

    For ``sin(150 p)`` at 0 a central difference with step ``h`` errs, relative to the derivative,
    by about ``(150 h)^2 / 6``. ``check_grads`` steps by its ``eps`` times a random tangent (1.76
    at its seed): at ``eps = 1e-4`` the error is 1.2e-4, above its float64 tolerance of 1e-5, and
    at ``eps = 1e-6`` it is 1.2e-8.
    """
    check_parameter_gradients(_Scalar(0.0), lambda m: jnp.sin(150.0 * m.p[...]))


def test_a_correct_gradient_near_a_kink_passes() -> None:
    """A step shorter than the distance to a kink does not difference across it.

    The parameter is 5e-5 from ``leaky_relu``'s kink. ``check_grads`` steps by its ``eps`` times a
    random tangent (1.76 at its seed): at ``eps = 1e-4`` the step reaches 1.8e-4, straddles the
    kink and differences to 1.26 where the derivative gives 1.76; at ``eps = 1e-6`` it stays on
    one side.
    """
    check_parameter_gradients(_Scalar(5e-5), lambda m: jax.nn.leaky_relu(m.p[...], 0.2))


@pytest.mark.parametrize(
    "bad_eps", [0.0, -1e-6, float("nan"), float("inf"), True, False, np.bool_(True)]
)
def test_invalid_eps_is_refused_before_evaluating_loss(bad_eps: float) -> None:
    called = False

    def param_loss(module: _Affine) -> jax.Array:
        nonlocal called
        called = True
        return _loss_in_parameters(module)

    def input_loss(module: _Affine, x: jax.Array) -> jax.Array:
        nonlocal called
        called = True
        return _loss_in_input(module, x)

    with pytest.raises(ValueError, match="eps"):
        check_parameter_gradients(_Affine(), param_loss, eps=bad_eps)
    with pytest.raises(ValueError, match="eps"):
        check_input_gradients(_Affine(), input_loss, _X, eps=bad_eps)
    assert not called


def test_explicit_eps_controls_finite_difference_step_on_params_and_inputs() -> None:
    # Parameter sits 5e-7 from the leaky_relu kink: default 1e-6 straddles it, 1e-7 stays clear.
    near_kink = _Scalar(5e-7)
    with pytest.raises(AssertionError):
        check_parameter_gradients(near_kink, lambda m: jax.nn.leaky_relu(m.p[...], 0.2))
    grad = check_parameter_gradients(
        near_kink, lambda m: jax.nn.leaky_relu(m.p[...], 0.2), eps=1e-7
    )
    assert_forward_error(_value(grad, "p"), np.float64(1.0), condition=1.0, what="kink param grad")

    # Input sits 5e-7 from the leaky_relu kink: default 1e-6 straddles it, 1e-7 stays clear.
    x_near = jnp.asarray(5e-7)
    with pytest.raises(AssertionError):
        check_input_gradients(_Affine(), lambda _m, x: jax.nn.leaky_relu(x, 0.2), x_near)
    in_grad = check_input_gradients(
        _Affine(), lambda _m, x: jax.nn.leaky_relu(x, 0.2), x_near, eps=1e-7
    )
    assert_forward_error(in_grad, np.float64(1.0), condition=1.0, what="kink input grad")


class _CustomState(nnx.Variable[jax.Array]):
    """Non-Param NNX variable differentiated via an explicit ``wrt`` filter."""


class _MixedState(nnx.Module):
    def __init__(self) -> None:
        self.w = nnx.Param(jnp.array([2.0, -3.0], dtype=jnp.float32))
        self.scale = _CustomState(jnp.array([4.0, 5.0], dtype=jnp.float32))


def test_wrt_selects_only_matching_state_and_refuses_empty_selection() -> None:
    grad_w = check_parameter_gradients(_Affine(), _loss_in_parameters, wrt=nnx.PathContains("w"))
    assert set(grad_w.keys()) == {"w"}
    assert_forward_error(
        _value(grad_w, "w"), np.outer(_X, _C), condition=1.0, what="wrt filtered w grad"
    )

    mixed = _MixedState()
    grad_scale = check_parameter_gradients(
        mixed, lambda m: jnp.sum(m.w[...] * m.scale[...]), wrt=_CustomState
    )
    assert set(grad_scale.keys()) == {"scale"}
    assert_forward_error(
        _value(grad_scale, "scale"),
        np.array([2.0, -3.0], dtype=np.float64),
        condition=1.0,
        what="wrt custom state grad",
    )

    with pytest.raises(ValueError, match="wrt"):
        check_parameter_gradients(_Affine(), _loss_in_parameters, wrt=nnx.PathContains("missing"))


class _EmbedNet(nnx.Module):
    """Module holding a default-dtype ``nnx.Embed`` whose compute dtype follows float64 checks."""

    def __init__(self, *, rngs: nnx.Rngs, dtype: jax.typing.DTypeLike | None = None) -> None:
        self.embed = nnx.Embed(6, 4, dtype=dtype, rngs=rngs)
        self.head = nnx.Linear(4, 2, rngs=rngs)

    def __call__(self, tokens: jax.Array) -> jax.Array:
        return self.head(jnp.tanh(self.embed(tokens)))


def test_nnx_embed_parameters_promote_to_float64_without_mutating_caller() -> None:
    module = _EmbedNet(rngs=nnx.Rngs(0))
    tokens = jnp.array([0, 2, 5, 1], dtype=jnp.int32)
    initial_dtype = module.embed.dtype

    grad = check_parameter_gradients(
        module,
        lambda m: jnp.sum(jnp.sin(m(tokens))),
        modes=("rev",),
    )

    embed_grad = grad["embed"]
    assert isinstance(embed_grad, nnx.State)
    assert _value(embed_grad, "embedding").dtype == np.float64
    assert module.embed.dtype == initial_dtype
    assert module.embed.embedding[...].dtype == jnp.float32

    # Explicit narrow-precision dtype override (dtype != param_dtype) stays untouched.
    narrow = _EmbedNet(rngs=nnx.Rngs(1), dtype=jnp.bfloat16)
    out_dtypes: list[jnp.dtype] = []

    def observe_loss(m: _EmbedNet, x: jax.Array) -> jax.Array:
        embedded = m.embed(tokens)
        out_dtypes.append(embedded.dtype)
        return jnp.sum(x * jnp.asarray(embedded[0, :2], dtype=x.dtype))

    check_input_gradients(narrow, observe_loss, jnp.array([1.0, -2.0], dtype=jnp.float32))
    assert out_dtypes[0] == jnp.bfloat16
    assert narrow.embed.dtype == jnp.bfloat16


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="google/flax#5656; avitai/substrax#158",
)
def test_upstream_flax_embed_follows_cast_parameter_dtype() -> None:
    """Canary: XPASSes once Flax ships #5657 so avitai/substrax#158 removes the helper."""
    with jax.enable_x64(True):
        embed = nnx.Embed(6, 4, rngs=nnx.Rngs(0))
        graphdef, state = nnx.split(embed)
        state_f64 = jax.tree.map(lambda leaf: leaf.astype(jnp.float64), state)
        embed_f64 = nnx.merge(graphdef, state_f64)
        out = embed_f64(jnp.array([0, 1], dtype=jnp.int32))
        assert out.dtype == jnp.float64
