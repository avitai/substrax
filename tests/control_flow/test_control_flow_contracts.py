"""Contracts of the control-flow loops against closed forms, with derived error bounds.

The loop under test is the linear recurrence ``x_{k+1} = a * x_k``, run while ``k < n`` with
``n`` a traced input, so the number of steps depends on the data. In exact arithmetic its result
is ``x_n = a**n * x0``, with ``d x_n / d x0 = a**n`` and ``d x_n / d a = n * a**(n - 1) * x0``.

Error bounds, from Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM 2002.
Every floating-point operation is correctly rounded, ``fl(x op y) = (x op y)(1 + delta)`` with
``|delta| <= u``, the unit roundoff: ``2**-24`` for float32 and ``2**-53`` for float64 (§2.2,
eq. (2.4)). A product of ``k`` factors ``(1 + delta_i)`` is ``1 + theta_k`` with
``|theta_k| <= gamma_k = k u / (1 - k u)`` (Lemma 3.1, eq. (3.4)). Write ``xh_k`` for the
computed ``x_k``. Then:

- The value: ``xh_n`` is ``n`` multiplications of the stored inputs, so
  ``|xh_n - x_n| <= gamma_n |x_n|``.
- ``d/dx0``: forward mode carries ``t_{k+1} = a t_k`` and reverse mode ``c_k = a c_{k+1}`` from
  ``c_n = 1``; either is ``n`` multiplications, so ``gamma_n``.
- ``d/da`` in reverse mode is ``sum_{k<n} c_{k+1} xh_k``. Each term is a product carrying at most
  ``(n - 1 - k) + k + 1 = n`` rounding factors. Summing ``n`` terms in any order puts at most
  ``n - 1`` additions on any one term (§4.2, the bound (4.4) and the remark that follows it), so
  every term carries at most ``2n - 1`` factors; the terms are positive (``a, x0 > 0``), so
  ``|gh - g| <= gamma_{2n-1} g``.
- ``d/da`` in forward mode carries ``t_{k+1} = fl(fl(a t_k) + xh_k)``: the term from ``xh_k``
  carries ``k`` factors from ``xh_k``, one from its addition and two for each of the
  ``n - 1 - k`` later steps, ``k + 1 + 2(n - 1 - k) <= 2n - 1``: ``gamma_{2n-1}`` again.

A fused multiply-add rounds once where the bound counts two, so the bounds hold with or without
contraction. Selects, copies and additions of exact zeros (finished lanes under ``vmap``, untaken
branches) do not round. The exact values are rational numbers computed from the inputs as stored
in the dtype, so the comparison itself does not round. Each test's docstring names its bound.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Generator
from fractions import Fraction
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from substrax.control_flow import (
    nonbatchable,
    nondifferentiable_backward,
    RematConfig,
    scan,
    unvmap_all,
    unvmap_any,
    unvmap_max,
    while_loop,
)
from substrax.control_flow.errors import branched_error_if, error_if
from substrax.devices import build_remat_offload_policy
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number


_UNIT_ROUNDOFF = {"float32": Fraction(1, 2**24), "float64": Fraction(1, 2**53)}
_DTYPES = ["float32", "float64"]
_A = 1.1
_X0 = 0.7
_STEPS = [13, 40]
_KIND_OPTIONS: dict[str, dict[str, Any]] = {
    "lax": {},
    "bounded": {"max_steps": 64},
    "checkpointed": {"max_steps": 64},
}
# Lanes of a batch that finish at different steps, one of them before the first step.
_LANE_STEPS = [0, 1, 13, 40]
_LANE_A = [1.1, 0.9, 1.05, 1.02]
_LANE_X0 = [0.7, 1.3, 0.5, 0.9]
_BUFFER_LENGTH = 48
# A failed run-time check raises from inside a callback, and jax picks the wrapper by dispatch
# path: a jitted function's first call raises `JaxRuntimeError`, a call through its cached
# executable raises `ValueError` (probed on jax 0.11.1). The message is the contract.
_RUN_TIME_ERRORS = (jax.errors.JaxRuntimeError, ValueError)


def _gamma(k: int, dtype: str) -> Fraction:
    """Higham's ``gamma_k = k u / (1 - k u)`` for the dtype's unit roundoff (eq. (3.4))."""
    u = _UNIT_ROUNDOFF[dtype]
    assert k >= 0
    assert k * u < 1
    return k * u / (1 - k * u)


@contextlib.contextmanager
def _precision(dtype: str) -> Generator[None]:
    """Run the block with 64-bit types enabled for float64, scoped to the block."""
    if dtype == "float64":
        with jax.enable_x64(True):
            yield
    else:
        yield


def _stored(value: float, dtype: str) -> Fraction:
    """The exact rational value of ``value`` as stored in ``dtype``."""
    return Fraction(float(np.asarray(value, dtype=dtype)))


def _assert_within(computed: Any, exact: Fraction, k: int, dtype: str, what: str) -> None:
    """Assert ``|computed - exact| <= gamma_k |exact|`` exactly, and the dtype is ``dtype``."""
    assert np.dtype(computed.dtype) == np.dtype(dtype), f"{what}: dtype {computed.dtype}"
    error = abs(Fraction(float(computed)) - exact)
    bound = _gamma(k, dtype) * abs(exact)
    assert error <= bound, (
        f"{what}: |error| {float(error):.3e} exceeds gamma_{k} |exact| {float(bound):.3e}"
    )


def _power(a: Any, x0: Any, n: Any, kind: Any, **options: Any) -> Any:
    """``x_n`` of ``x_{k+1} = a x_k``, run while ``k < n``."""

    def cond_fun(carry: Any) -> Any:
        k, _ = carry
        return k < n

    def body_fun(carry: Any) -> Any:
        k, x = carry
        return k + 1, a * x

    _, x = while_loop(cond_fun, body_fun, (jnp.zeros_like(n), x0), kind=kind, **options)
    return x


def _inputs(dtype: str, n: int) -> tuple[Any, Any, Any]:
    """``a``, ``x0`` in ``dtype`` and ``n`` as a traced-able integer array."""
    return jnp.asarray(_A, dtype), jnp.asarray(_X0, dtype), jnp.asarray(n)


def _closed_form(a: Fraction, x0: Fraction, n: int) -> tuple[Fraction, Fraction, Fraction]:
    """``x_n``, ``d x_n / d a`` and ``d x_n / d x0``, exactly."""
    d_a = n * a ** (n - 1) * x0 if n > 0 else Fraction(0)
    return a**n * x0, d_a, a**n


def _lanes(dtype: str) -> tuple[Any, Any, Any]:
    """Batched ``a``, ``x0`` and ``n``, one lane per entry of the lane constants."""
    return (
        jnp.asarray(_LANE_A, dtype),
        jnp.asarray(_LANE_X0, dtype),
        jnp.asarray(_LANE_STEPS),
    )


def _lane_closed_forms(dtype: str) -> list[tuple[Fraction, Fraction, Fraction]]:
    return [
        _closed_form(_stored(a, dtype), _stored(x0, dtype), n)
        for a, x0, n in zip(_LANE_A, _LANE_X0, _LANE_STEPS, strict=True)
    ]


def _bound_2n_minus_1(n: int) -> int:
    """The rounding-factor count ``2n - 1`` of the ``d/da`` bound, zero for no steps."""
    return max(2 * n - 1, 0)


# --- (a) closed forms per kind, value and both modes --------------------------------------


@pytest.mark.parametrize("n", _STEPS)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("kind", ["lax", "bounded", "checkpointed"])
def test_value_is_the_closed_form_within_gamma_n(kind: str, dtype: str, n: int) -> None:
    """Under ``jit``, ``x_n`` is within ``gamma_n`` of ``a**n x0``."""
    with _precision(dtype):
        a, x0, steps = _inputs(dtype, n)
        x = jax.jit(lambda a, x0, steps: _power(a, x0, steps, kind, **_KIND_OPTIONS[kind]))(
            a, x0, steps
        )
    value, _, _ = _closed_form(_stored(_A, dtype), _stored(_X0, dtype), n)
    _assert_within(x, value, n, dtype, "x_n")


@pytest.mark.parametrize("n", _STEPS)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("kind", ["bounded", "checkpointed"])
def test_reverse_mode_gradients_are_the_closed_form(kind: str, dtype: str, n: int) -> None:
    """``grad`` and ``jacrev``: ``d/da`` within ``gamma_{2n-1}``, ``d/dx0`` within ``gamma_n``."""

    def f(a: Any, x0: Any, steps: Any) -> Any:
        return _power(a, x0, steps, kind, **_KIND_OPTIONS[kind])

    with _precision(dtype):
        a, x0, steps = _inputs(dtype, n)
        grads = jax.jit(jax.grad(f, argnums=(0, 1)))(a, x0, steps)
        jacobians = jax.jit(jax.jacrev(f, argnums=(0, 1)))(a, x0, steps)
    _, d_a, d_x0 = _closed_form(_stored(_A, dtype), _stored(_X0, dtype), n)
    for name, (g_a, g_x0) in (("grad", grads), ("jacrev", jacobians)):
        _assert_within(g_a, d_a, 2 * n - 1, dtype, f"{name} d/da")
        _assert_within(g_x0, d_x0, n, dtype, f"{name} d/dx0")


@pytest.mark.parametrize("n", _STEPS)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("kind", ["lax", "bounded"])
def test_forward_mode_derivatives_are_the_closed_form(kind: str, dtype: str, n: int) -> None:
    """``jacfwd`` and ``jvp``: ``d/da`` within ``gamma_{2n-1}``, ``d/dx0`` within ``gamma_n``."""

    def f(a: Any, x0: Any, steps: Any) -> Any:
        return _power(a, x0, steps, kind, **_KIND_OPTIONS[kind])

    with _precision(dtype):
        a, x0, steps = _inputs(dtype, n)
        jac_a, jac_x0 = jax.jit(jax.jacfwd(f, argnums=(0, 1)))(a, x0, steps)
        _, t_a = jax.jvp(lambda a: f(a, x0, steps), (a,), (jnp.ones_like(a),))
        _, t_x0 = jax.jvp(lambda x0: f(a, x0, steps), (x0,), (jnp.ones_like(x0),))
    _, d_a, d_x0 = _closed_form(_stored(_A, dtype), _stored(_X0, dtype), n)
    _assert_within(jac_a, d_a, 2 * n - 1, dtype, "jacfwd d/da")
    _assert_within(jac_x0, d_x0, n, dtype, "jacfwd d/dx0")
    _assert_within(t_a, d_a, 2 * n - 1, dtype, "jvp d/da")
    _assert_within(t_x0, d_x0, n, dtype, "jvp d/dx0")


# --- (b) fewer checkpoints than steps: the replayed steps give the same gradient -----------


@pytest.mark.parametrize("n", _STEPS)
@pytest.mark.parametrize("dtype", _DTYPES)
def test_two_checkpoints_give_the_closed_form_gradient(dtype: str, n: int) -> None:
    """With two checkpoints and no ``max_steps``, most steps are recomputed on the backward pass.

    A recomputed step is the same correctly rounded multiplication, so the bounds of the
    module docstring hold unchanged: ``d/da`` within ``gamma_{2n-1}``, ``d/dx0`` within
    ``gamma_n``.
    """

    def f(a: Any, x0: Any, steps: Any) -> Any:
        return _power(a, x0, steps, "checkpointed", checkpoints=2)

    with _precision(dtype):
        a, x0, steps = _inputs(dtype, n)
        x = jax.jit(f)(a, x0, steps)
        g_a, g_x0 = jax.jit(jax.grad(f, argnums=(0, 1)))(a, x0, steps)
    value, d_a, d_x0 = _closed_form(_stored(_A, dtype), _stored(_X0, dtype), n)
    _assert_within(x, value, n, dtype, "x_n")
    _assert_within(g_a, d_a, 2 * n - 1, dtype, "d/da")
    _assert_within(g_x0, d_x0, n, dtype, "d/dx0")


# --- (c) vmap with lanes finishing at different steps --------------------------------------


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("kind", ["lax", "bounded", "checkpointed"])
def test_vmap_value_of_each_lane_is_its_closed_form(kind: str, dtype: str) -> None:
    """Each lane's ``x_n`` is within ``gamma_{n_i}`` of its own closed form."""

    def f(a: Any, x0: Any, steps: Any) -> Any:
        return _power(a, x0, steps, kind, **_KIND_OPTIONS[kind])

    with _precision(dtype):
        values = jax.jit(jax.vmap(f))(*_lanes(dtype))
    for lane, (n, (value, _, _)) in enumerate(
        zip(_LANE_STEPS, _lane_closed_forms(dtype), strict=True)
    ):
        _assert_within(values[lane], value, n, dtype, f"lane {lane} x_n")


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("kind", ["bounded", "checkpointed"])
def test_vmap_grad_of_each_lane_is_its_closed_form(kind: str, dtype: str) -> None:
    """``vmap(grad)``: lane ``i`` within ``gamma_{2n_i-1}`` (``d/da``), ``gamma_{n_i}`` (``d/dx0``).

    A finished lane is held by a select, whose transpose sends it an exact zero cotangent, so
    the extra steps the batch takes add only exact zeros to its sums.
    """

    def f(a: Any, x0: Any, steps: Any) -> Any:
        return _power(a, x0, steps, kind, **_KIND_OPTIONS[kind])

    with _precision(dtype):
        g_a, g_x0 = jax.jit(jax.vmap(jax.grad(f, argnums=(0, 1))))(*_lanes(dtype))
    for lane, (n, (_, d_a, d_x0)) in enumerate(
        zip(_LANE_STEPS, _lane_closed_forms(dtype), strict=True)
    ):
        _assert_within(g_a[lane], d_a, _bound_2n_minus_1(n), dtype, f"lane {lane} d/da")
        _assert_within(g_x0[lane], d_x0, n, dtype, f"lane {lane} d/dx0")


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("kind", ["lax", "bounded"])
def test_vmap_jacfwd_of_each_lane_is_its_closed_form(kind: str, dtype: str) -> None:
    """``vmap(jacfwd)``: lane ``i`` within ``gamma_{2n_i-1}`` (``d/da``), ``gamma_{n_i}``."""

    def f(a: Any, x0: Any, steps: Any) -> Any:
        return _power(a, x0, steps, kind, **_KIND_OPTIONS[kind])

    with _precision(dtype):
        j_a, j_x0 = jax.jit(jax.vmap(jax.jacfwd(f, argnums=(0, 1))))(*_lanes(dtype))
    for lane, (n, (_, d_a, d_x0)) in enumerate(
        zip(_LANE_STEPS, _lane_closed_forms(dtype), strict=True)
    ):
        _assert_within(j_a[lane], d_a, _bound_2n_minus_1(n), dtype, f"lane {lane} d/da")
        _assert_within(j_x0[lane], d_x0, n, dtype, f"lane {lane} d/dx0")


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("kind", ["bounded", "checkpointed"])
def test_grad_of_a_summed_batch_is_the_sum_of_single_run_gradients(kind: str, dtype: str) -> None:
    """``grad(sum(vmap))`` with ``a`` shared equals the sum of each lane's own gradient.

    The batched gradient ``gh`` sums ``N = sum_i n_i`` positive terms, each a product carrying at
    most ``n_max`` factors, in an order the batching chooses: at most ``N - 1`` additions per
    term, so ``|gh - g| <= gamma_{n_max+N-1} g`` with ``g = sum_i g_i`` exact. Each single run
    ``gh_i`` is within ``gamma_{2n_i-1} g_i`` of its ``g_i``. Hence
    ``|gh - sum_i gh_i| <= gamma_{n_max+N-1} g + sum_i gamma_{2n_i-1} g_i``, checked exactly.
    """

    def f(a: Any, x0: Any, steps: Any) -> Any:
        return _power(a, x0, steps, kind, **_KIND_OPTIONS[kind])

    with _precision(dtype):
        _, x0s, steps = _lanes(dtype)
        a = jnp.asarray(_A, dtype)
        batched = jax.jit(
            jax.grad(
                lambda a, x0s, steps: jnp.sum(jax.vmap(f, in_axes=(None, 0, 0))(a, x0s, steps))
            )
        )(a, x0s, steps)
        singles = [jax.jit(jax.grad(f))(a, x0s[i], steps[i]) for i in range(len(_LANE_STEPS))]
    exact_a = _stored(_A, dtype)
    exact = [
        _closed_form(exact_a, _stored(x0, dtype), n)[1]
        for x0, n in zip(_LANE_X0, _LANE_STEPS, strict=True)
    ]
    total = sum(exact, Fraction(0))
    terms = sum(_LANE_STEPS)
    _assert_within(batched, total, max(_LANE_STEPS) + terms - 1, dtype, "batched d/da")
    for lane, (single, g, n) in enumerate(zip(singles, exact, _LANE_STEPS, strict=True)):
        _assert_within(single, g, _bound_2n_minus_1(n), dtype, f"single run {lane} d/da")
    allowed = _gamma(max(_LANE_STEPS) + terms - 1, dtype) * total + sum(
        (_gamma(_bound_2n_minus_1(n), dtype) * g for g, n in zip(exact, _LANE_STEPS, strict=True)),
        Fraction(0),
    )
    summed_singles = sum((Fraction(float(s)) for s in singles), Fraction(0))
    assert abs(Fraction(float(batched)) - summed_singles) <= allowed


# --- (d) the remaining transforms ----------------------------------------------------------


@pytest.mark.parametrize("dtype", _DTYPES)
def test_jvp_of_grad_under_bounded(dtype: str) -> None:
    """Forward over reverse: ``d/da`` of ``d x_n / d x0 = a**n`` is ``n a**(n-1)``.

    The reverse pass computes ``c_k = a c_{k+1}`` from ``c_n = 1``; its tangent carries
    ``dc_k = fl(fl(a dc_{k+1}) + c_{k+1})``. The term ``c_{k+1}`` carries ``n - 1 - k`` factors,
    one from its addition and two for each of the ``k`` later steps:
    ``n + k <= 2n - 1``, so ``gamma_{2n-1}``; the primal ``a**n`` is within ``gamma_n``.
    """
    n = 13

    def grad_x0(a: Any, x0: Any, steps: Any) -> Any:
        return jax.grad(lambda x0: _power(a, x0, steps, "bounded", max_steps=64))(x0)

    with _precision(dtype):
        a, x0, steps = _inputs(dtype, n)
        primal, tangent = jax.jvp(lambda a: grad_x0(a, x0, steps), (a,), (jnp.ones_like(a),))
    exact_a = _stored(_A, dtype)
    _assert_within(primal, exact_a**n, n, dtype, "d/dx0")
    _assert_within(tangent, n * exact_a ** (n - 1), 2 * n - 1, dtype, "d/da d/dx0")


@pytest.mark.parametrize(
    "transform",
    [
        lambda f, a: jax.jvp(f, (a,), (jnp.ones_like(a),)),
        lambda f, a: jax.jacfwd(f)(a),
    ],
    ids=["jvp", "jacfwd"],
)
def test_checkpointed_refuses_forward_mode(transform: Callable[[Any, Any], Any]) -> None:
    """The checkpointed loop is a ``custom_vjp``, which JAX refuses to differentiate forward."""
    a, x0, steps = _inputs("float32", 5)
    with pytest.raises(TypeError, match="custom_vjp"):
        transform(lambda a: _power(a, x0, steps, "checkpointed", max_steps=64), a)


# --- (e) scan ------------------------------------------------------------------------------


def _scan_power(a: Any, x0: Any, n: int, kind: Any, checkpoints: Any) -> Any:
    """``(x_n, [x_0, ..., x_{n-1}])`` by ``scan``, or by ``jax.lax.scan`` for ``kind=None``."""

    def step(carry: Any, _: Any) -> tuple[Any, Any]:
        return a * carry, carry

    if kind is None:
        return jax.lax.scan(step, x0, None, length=n)
    return scan(step, x0, None, n, kind=kind, checkpoints=checkpoints)


_SCAN_CASES = [("lax", None), ("checkpointed", None), ("checkpointed", 2), ("checkpointed", "all")]


@pytest.mark.parametrize("n", _STEPS)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(("kind", "checkpoints"), _SCAN_CASES)
def test_scan_matches_lax_scan(kind: str, checkpoints: Any, dtype: str, n: int) -> None:
    """``scan`` against ``jax.lax.scan`` on the same steps.

    ``kind="lax"`` is ``lax.scan`` itself, so every output and gradient is bitwise equal. For
    the checkpointed lowering the outputs, and ``d x_n / d x0``, are chains of the same
    correctly rounded multiplications of the same operands in the same order, so they are
    bitwise equal too; ``d/da`` sums its terms in the lowering's own order, so it is checked
    against the closed form within ``gamma_{2n-1}``.
    """

    def carry_out(a: Any, x0: Any, kind: Any) -> Any:
        return _scan_power(a, x0, n, kind, checkpoints)[0]

    with _precision(dtype):
        a, x0, _ = _inputs(dtype, n)
        out = jax.jit(lambda a, x0: _scan_power(a, x0, n, kind, checkpoints))(a, x0)
        ref = jax.jit(lambda a, x0: _scan_power(a, x0, n, None, None))(a, x0)
        grads = jax.jit(jax.grad(lambda a, x0: carry_out(a, x0, kind), argnums=(0, 1)))(a, x0)
        ref_grads = jax.jit(jax.grad(lambda a, x0: carry_out(a, x0, None), argnums=(0, 1)))(a, x0)
        lanes_a, lanes_x0, _ = _lanes(dtype)
        batched = jax.jit(jax.vmap(lambda a, x0: _scan_power(a, x0, n, kind, checkpoints)))(
            lanes_a, lanes_x0
        )
        batched_ref = jax.jit(jax.vmap(lambda a, x0: _scan_power(a, x0, n, None, None)))(
            lanes_a, lanes_x0
        )
    for got, want in zip(
        jax.tree.leaves((out, batched)), jax.tree.leaves((ref, batched_ref)), strict=True
    ):
        assert got.dtype == want.dtype
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    np.testing.assert_array_equal(np.asarray(grads[1]), np.asarray(ref_grads[1]))
    value, d_a, d_x0 = _closed_form(_stored(_A, dtype), _stored(_X0, dtype), n)
    _assert_within(out[0], value, n, dtype, "x_n")
    _assert_within(grads[1], d_x0, n, dtype, "d/dx0")
    if kind == "lax":
        np.testing.assert_array_equal(np.asarray(grads[0]), np.asarray(ref_grads[0]))
    _assert_within(grads[0], d_a, 2 * n - 1, dtype, "d/da")


# --- (f) buffers ---------------------------------------------------------------------------


def _record(a: Any, x0: Any, buf: Any, n: Any, kind: Any) -> Any:
    """Write ``x_k`` into ``buf[k]`` for ``k < n``: a buffer of ``while_loop``, or a plain array."""

    def cond_fun(carry: Any) -> Any:
        k, _, _ = carry
        return k < n

    def body_fun(carry: Any) -> Any:
        k, x, buf = carry
        return k + 1, a * x, buf.at[k].set(x)

    init = (jnp.zeros_like(n), x0, buf)
    if kind is None:
        return jax.lax.while_loop(cond_fun, body_fun, init)
    return while_loop(
        cond_fun, body_fun, init, buffers=lambda carry: carry[2], kind=kind, **_KIND_OPTIONS[kind]
    )


def _geometric(a: Fraction, n: int) -> Fraction:
    """``sum_{k<n} a**k``: the derivative of ``sum(buf)`` with respect to ``x0``."""
    return sum((a**k for k in range(n)), Fraction(0))


def _buffer_bound(n: int) -> int:
    """Rounding factors on ``d sum(buf) / d x0``: ``2n - 2``, zero for no steps.

    Reverse mode accumulates ``c_k = fl(1 + fl(a c_{k+1}))`` (Horner), so the term ``a**j``
    carries ``j`` multiplications and ``j`` additions, at most ``2(n - 1)``. Forward mode makes
    ``a**k`` in ``k`` multiplications and sums ``n`` positive terms with at most ``n - 1``
    additions per term: ``k + n - 1 <= 2n - 2``.
    """
    return max(2 * n - 2, 0)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("kind", ["lax", "bounded", "checkpointed"])
def test_buffer_writes_match_a_plain_array_update(kind: str, dtype: str) -> None:
    """A buffer holds exactly what the same writes to a plain array hold, alone and under vmap.

    The writes are copies of ``x_k``, each made by the same multiplications, so the results are
    bitwise equal to ``lax.while_loop`` on a plain array.
    """
    with _precision(dtype):
        a, x0, steps = _inputs(dtype, 40)
        buf = jnp.zeros(_BUFFER_LENGTH, dtype)
        got = jax.jit(lambda a, x0, buf, steps: _record(a, x0, buf, steps, kind))(a, x0, buf, steps)
        want = jax.jit(lambda a, x0, buf, steps: _record(a, x0, buf, steps, None))(
            a, x0, buf, steps
        )
        lanes_a, lanes_x0, lanes_steps = _lanes(dtype)
        lanes_buf = jnp.zeros((len(_LANE_STEPS), _BUFFER_LENGTH), dtype)
        got_lanes = jax.jit(jax.vmap(lambda a, x0, b, s: _record(a, x0, b, s, kind)))(
            lanes_a, lanes_x0, lanes_buf, lanes_steps
        )
        want_lanes = jax.jit(jax.vmap(lambda a, x0, b, s: _record(a, x0, b, s, None)))(
            lanes_a, lanes_x0, lanes_buf, lanes_steps
        )
    for g, w in zip(
        jax.tree.leaves((got, got_lanes)), jax.tree.leaves((want, want_lanes)), strict=True
    ):
        assert g.dtype == w.dtype
        np.testing.assert_array_equal(np.asarray(g), np.asarray(w))


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("kind", ["lax", "bounded", "checkpointed"])
def test_gradient_through_buffer_writes_is_the_closed_form(kind: str, dtype: str) -> None:
    """``d sum(buf) / d x0 = sum_{k<n} a**k`` within ``gamma_{2n-2}``, per lane under vmap.

    Reverse mode for ``bounded`` and ``checkpointed``, forward mode for ``lax``. For the reverse
    kinds, the gradient with respect to the initial buffer is exactly 1 at every slot the loop
    never writes. The written slots are not checked: the buffer's transpose passes the
    cotangent through instead of zeroing it, because a buffer location is written once and the
    initial content there is never read (the restriction ``while_loop`` documents), and the
    reference suite zeroes those slots before comparing.
    """

    def loss(x0: Any, buf: Any, a: Any, steps: Any) -> Any:
        return jnp.sum(_record(a, x0, buf, steps, kind)[2])

    def d_x0(x0: Any, buf: Any, a: Any, steps: Any) -> Any:
        if kind == "lax":
            return jax.jvp(lambda x0: loss(x0, buf, a, steps), (x0,), (jnp.ones_like(x0),))[1]
        return jax.grad(loss)(x0, buf, a, steps)

    with _precision(dtype):
        lanes_a, lanes_x0, lanes_steps = _lanes(dtype)
        lanes_buf = jnp.zeros((len(_LANE_STEPS), _BUFFER_LENGTH), dtype)
        grads = jax.jit(jax.vmap(d_x0))(lanes_x0, lanes_buf, lanes_a, lanes_steps)
        buf_grads = (
            None
            if kind == "lax"
            else jax.jit(jax.vmap(jax.grad(loss, argnums=1)))(
                lanes_x0, lanes_buf, lanes_a, lanes_steps
            )
        )
    for lane, (a, n) in enumerate(zip(_LANE_A, _LANE_STEPS, strict=True)):
        exact = _geometric(_stored(a, dtype), n)
        _assert_within(grads[lane], exact, _buffer_bound(n), dtype, f"lane {lane} d/dx0")
        if buf_grads is not None:
            np.testing.assert_array_equal(
                np.asarray(buf_grads[lane, n:]), np.ones(_BUFFER_LENGTH - n, dtype)
            )


# --- (g) the remaining reachable paths: buffers under grad(vmap), scan buffers, errors -----


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("kind", ["bounded", "checkpointed"])
def test_grad_of_a_batched_buffer_loop_is_each_lanes_closed_form(kind: str, dtype: str) -> None:
    """``grad(sum(vmap))`` through buffer writes: lane ``i`` within ``gamma_{2n_i-2}``.

    Batching first and differentiating second runs the batched buffer write's own JVP and
    transpose rules; per lane the arithmetic is that of ``_buffer_bound``.
    """

    def total(x0s: Any, bufs: Any, lanes_a: Any, steps: Any) -> Any:
        records = jax.vmap(lambda a, x0, b, s: _record(a, x0, b, s, kind))(
            lanes_a, x0s, bufs, steps
        )
        return jnp.sum(records[2])

    with _precision(dtype):
        lanes_a, lanes_x0, lanes_steps = _lanes(dtype)
        lanes_buf = jnp.zeros((len(_LANE_STEPS), _BUFFER_LENGTH), dtype)
        grads = jax.jit(jax.grad(total))(lanes_x0, lanes_buf, lanes_a, lanes_steps)
    for lane, (a, n) in enumerate(zip(_LANE_A, _LANE_STEPS, strict=True)):
        exact = _geometric(_stored(a, dtype), n)
        _assert_within(grads[lane], exact, _buffer_bound(n), dtype, f"lane {lane} d/dx0")


@pytest.mark.parametrize(
    "select",
    [lambda carry: carry[2], lambda carry: (carry[2],)],
    ids=["one-node", "tuple"],
)
@pytest.mark.parametrize("dtype", _DTYPES)
def test_scan_with_carry_buffers_matches_lax_scan(dtype: str, select: Callable[[Any], Any]) -> None:
    """A checkpointed ``scan`` whose carry holds a buffer gives ``lax.scan``'s outputs exactly.

    The outputs are copies and chains of the same multiplications, so they are bitwise equal.
    """
    n = 13

    def step(carry: Any, _: Any) -> tuple[Any, Any]:
        k, x, buf = carry
        return (k + 1, a * x, buf.at[k].set(x)), x

    with _precision(dtype):
        a, x0, _ = _inputs(dtype, n)
        init = (jnp.asarray(0), x0, jnp.zeros(_BUFFER_LENGTH, dtype))
        got = jax.jit(lambda init: scan(step, init, None, n, buffers=select, kind="checkpointed"))(
            init
        )
        want = jax.jit(lambda init: jax.lax.scan(step, init, None, length=n))(init)
    for g, w in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
        assert g.dtype == w.dtype
        np.testing.assert_array_equal(np.asarray(g), np.asarray(w))


def test_loop_arguments_are_checked() -> None:
    """An unknown ``kind``, ``bounded`` without ``max_steps`` and disagreeing scan lengths raise."""
    a, x0, steps = _inputs("float32", 3)
    with pytest.raises(ValueError, match="Unrecognised kind of while loop 'other'"):
        _power(a, x0, steps, "other")
    with pytest.raises(ValueError, match="requires `max_steps`"):
        _power(a, x0, steps, "bounded")
    with pytest.raises(ValueError, match="inconsistent lengths"):
        scan(lambda c, x: (c + x, c), x0, jnp.ones(3), 4, kind="checkpointed")
    for bad_max_steps in (True, False, 2.5):
        with pytest.raises(TypeError, match="max_steps"):
            while_loop(
                lambda x: x < 3,
                lambda x: x + 1,
                jnp.asarray(0),
                max_steps=bad_max_steps,  # type: ignore[arg-type]
                kind="bounded",
            )
    with pytest.raises(ValueError, match="max_steps"):
        while_loop(
            lambda x: x < 3,
            lambda x: x + 1,
            jnp.asarray(0),
            max_steps=-1,
            kind="bounded",
        )
    out = while_loop(
        lambda x: x < 3,
        lambda x: x + 1,
        jnp.asarray(0),
        max_steps=np.int64(3),  # type: ignore[arg-type]
        kind="bounded",
    )
    assert int(out) == 3


def _count_below_ten(counter: Any) -> Any:
    return counter < 10


def _increment_counter(counter: Any) -> Any:
    return counter + 1


@pytest.mark.parametrize("kind", ["lax", "checkpointed", "bounded"])
def test_while_loop_max_steps_validation_for_every_kind(kind: Any) -> None:
    """``while_loop`` validates ``max_steps`` uniformly across all three kinds."""
    # PEP 357 integer scalar returns 3, eagerly and under jit (and preserves loop integer dtype).
    eager_out = while_loop(
        _count_below_ten,
        _increment_counter,
        jnp.asarray(0),
        max_steps=np.int64(3),  # type: ignore[arg-type]
        kind=kind,
    )
    jit_out = jax.jit(
        lambda x0: while_loop(
            _count_below_ten,
            _increment_counter,
            x0,
            max_steps=np.int64(3),  # type: ignore[arg-type]
            kind=kind,
        )
    )(jnp.asarray(0))
    assert int(eager_out) == 3
    assert int(jit_out) == 3

    # max_steps=0 returns the initial value, eagerly and under jit.
    init_val = jnp.asarray(7)
    assert (
        int(while_loop(_count_below_ten, _increment_counter, init_val, max_steps=0, kind=kind)) == 7
    )
    zero_jit = jax.jit(
        lambda x0: while_loop(_count_below_ten, _increment_counter, x0, max_steps=0, kind=kind)
    )(init_val)
    assert int(zero_jit) == 7

    for bad_type in (True, False, 2.5):
        with pytest.raises(TypeError, match="max_steps"):
            while_loop(
                _count_below_ten,
                _increment_counter,
                jnp.asarray(0),
                max_steps=bad_type,  # type: ignore[arg-type]
                kind=kind,
            )

    with pytest.raises(ValueError, match="max_steps"):
        while_loop(_count_below_ten, _increment_counter, jnp.asarray(0), max_steps=-1, kind=kind)


def test_while_loop_checkpoints_and_base_validation() -> None:
    """``checkpoints`` and ``base`` follow ``substrax.validation`` and require ``base >= 2``."""
    # checkpoints on kind="checkpointed" with max_steps=3
    assert (
        int(
            while_loop(
                _count_below_ten,
                _increment_counter,
                jnp.asarray(0),
                max_steps=3,
                checkpoints=np.int64(2),  # type: ignore[arg-type]
                kind="checkpointed",
            )
        )
        == 3
    )
    assert (
        int(
            jax.jit(
                lambda x0: while_loop(
                    _count_below_ten,
                    _increment_counter,
                    x0,
                    max_steps=3,
                    checkpoints=np.int64(2),  # type: ignore[arg-type]
                    kind="checkpointed",
                )
            )(jnp.asarray(0))
        )
        == 3
    )
    for bad_type in (True, False, 2.5):
        with pytest.raises(TypeError, match="checkpoints"):
            while_loop(
                _count_below_ten,
                _increment_counter,
                jnp.asarray(0),
                max_steps=3,
                checkpoints=bad_type,  # type: ignore[arg-type]
                kind="checkpointed",
            )
    for bad_value in (0, -1):
        with pytest.raises(ValueError, match="checkpoints"):
            while_loop(
                _count_below_ten,
                _increment_counter,
                jnp.asarray(0),
                max_steps=3,
                checkpoints=bad_value,
                kind="checkpointed",
            )

    # base on kind="bounded" with max_steps=3
    assert (
        int(
            while_loop(
                _count_below_ten,
                _increment_counter,
                jnp.asarray(0),
                max_steps=3,
                base=np.int64(2),  # type: ignore[arg-type]
                kind="bounded",
            )
        )
        == 3
    )
    assert (
        int(
            jax.jit(
                lambda x0: while_loop(
                    _count_below_ten,
                    _increment_counter,
                    x0,
                    max_steps=3,
                    base=np.int64(2),  # type: ignore[arg-type]
                    kind="bounded",
                )
            )(jnp.asarray(0))
        )
        == 3
    )
    for bad_type in (True, False, 2.5):
        with pytest.raises(TypeError, match="base"):
            while_loop(
                _count_below_ten,
                _increment_counter,
                jnp.asarray(0),
                max_steps=3,
                base=bad_type,  # type: ignore[arg-type]
                kind="bounded",
            )
    for bad_value in (1, 0, -2):
        with pytest.raises(ValueError, match="base"):
            while_loop(
                _count_below_ten,
                _increment_counter,
                jnp.asarray(0),
                max_steps=3,
                base=bad_value,
                kind="bounded",
            )


def test_unvmap_reductions_reduce_over_the_batch() -> None:
    """Outside ``vmap`` each is its ``jnp`` reduction; under ``vmap`` it also reduces the batch."""
    flags = jnp.array([[True, False], [True, True]])
    counts = jnp.array([[1, 7], [3, 2]])
    assert bool(unvmap_all(flags)) is False
    assert bool(unvmap_any(flags)) is True
    assert int(unvmap_max(counts)) == 7
    np.testing.assert_array_equal(np.asarray(jax.vmap(unvmap_all)(flags)), [False, False])
    np.testing.assert_array_equal(np.asarray(jax.vmap(unvmap_any)(flags)), [True, True])
    np.testing.assert_array_equal(np.asarray(jax.vmap(unvmap_max)(counts)), [7, 7])


def test_error_if_raises_at_run_time_and_is_transparent_otherwise() -> None:
    """``error_if`` raises its message under ``jit`` and passes values and tangents through."""
    checked = jax.jit(lambda x: error_if(x, x < 0, "x must be non-negative"))
    assert float(checked(jnp.array(2.0))) == 2.0
    with pytest.raises(_RUN_TIME_ERRORS, match="x must be non-negative"):
        checked(jnp.array(-1.0)).block_until_ready()
    primal, tangent = jax.jvp(
        lambda x: error_if(x, x < 0, "unused"), (jnp.array(3.0),), (jnp.array(1.0),)
    )
    assert float(primal) == 3.0
    assert float(tangent) == 1.0
    unchecked = jnp.array(1.0)
    # A predicate that is false at trace time adds no check: the argument itself comes back.
    assert error_if(unchecked, False, "never") is unchecked
    with pytest.raises(ValueError, match="No arrays"):
        error_if(None, jnp.array(True), "nothing to attach to")


def test_branched_error_if_names_each_failing_batch_element() -> None:
    """Under ``vmap`` the error names the failing batch element and its own message."""
    checked = jax.jit(jax.vmap(lambda x, i: branched_error_if(x, x < 0, i, ["first", "second"])))
    with pytest.raises(_RUN_TIME_ERRORS, match=r"Batch index \(1,\) had error:\nsecond"):
        checked(jnp.array([1.0, -1.0]), jnp.array([0, 1])).block_until_ready()


def test_nonbatchable_accepts_only_a_constant_batch_when_allowed() -> None:
    """A constant batch is unbatched; a varying one raises at run time, or at trace time."""
    constant = jax.jit(jax.vmap(lambda x: nonbatchable(x, allow_constant_across_batch=True)))(
        jnp.array([2.0, 2.0])
    )
    np.testing.assert_array_equal(np.asarray(constant), [2.0, 2.0])
    varying = jax.jit(jax.vmap(lambda x: nonbatchable(x, allow_constant_across_batch=True)))
    with pytest.raises(_RUN_TIME_ERRORS, match="Nonconstant batch"):
        varying(jnp.array([1.0, 2.0])).block_until_ready()
    with pytest.raises(ValueError, match="cannot be vmap'd"):
        jax.vmap(nonbatchable)(jnp.array([1.0, 2.0]))


def test_nondifferentiable_backward_checks_cotangents_at_run_time_when_not_symbolic() -> None:
    """With ``symbolic=False`` a zero cotangent passes and a nonzero one raises at run time."""

    def guarded(x: Any, weight: Any) -> Any:
        return weight * nondifferentiable_backward(x, symbolic=False, msg="no cotangent here")

    grad = jax.jit(jax.grad(guarded))
    assert float(grad(jnp.array(1.0), jnp.array(0.0))) == 0.0
    with pytest.raises(_RUN_TIME_ERRORS, match="no cotangent here"):
        grad(jnp.array(1.0), jnp.array(2.0)).block_until_ready()


def test_error_if_under_jit_passes_tangents_through() -> None:
    """Under ``jit`` the predicate is traced, so the check is in the program and its JVP rule runs.

    The rule returns the primal through the check and the tangent unchanged: exactly 1 here.
    """
    primal, tangent = jax.jit(
        lambda x, t: jax.jvp(lambda x: error_if(x, x < 0, "unused"), (x,), (t,))
    )(jnp.array(3.0), jnp.array(1.0))
    assert float(primal) == 3.0
    assert float(tangent) == 1.0


@pytest.mark.parametrize(
    ("index", "message"),
    [(-1, "Got a negative value"), (5, "Got value 5 for `branched_error_if")],
)
def test_branched_error_if_refuses_an_index_outside_its_messages(index: int, message: str) -> None:
    """An index with no message raises a message saying so instead of an ``IndexError``."""
    checked = jax.jit(lambda x, i: branched_error_if(x, x < 0, i, ["only"]))
    with pytest.raises(_RUN_TIME_ERRORS, match=message):
        checked(jnp.array(-1.0), jnp.array(index)).block_until_ready()


def test_remat_config_validates_fields() -> None:
    """``RematConfig`` refuses non-callable policies, empty tags, and non-bool ``prevent_cse``."""
    cfg = RematConfig()
    assert cfg.policy is None
    assert cfg.checkpoint_name_tag is None
    assert cfg.prevent_cse is False

    with pytest.raises(TypeError, match="policy"):
        RematConfig(policy="not_callable")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="checkpoint_name_tag"):
        RematConfig(checkpoint_name_tag=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="checkpoint_name_tag"):
        RematConfig(checkpoint_name_tag="")
    with pytest.raises(TypeError, match="prevent_cse"):
        RematConfig(prevent_cse=1)  # type: ignore[arg-type]


@pytest.mark.parametrize("kind", ["lax", "checkpointed"])
@pytest.mark.parametrize(
    "remat",
    [
        RematConfig(),
        RematConfig(policy=jax.checkpoint_policies.dots_with_no_batch_dims_saveable),
        RematConfig(
            policy=jax.checkpoint_policies.save_only_these_names("step_carry"),
            checkpoint_name_tag="step_carry",
        ),
    ],
)
def test_scan_with_remat_matches_reference_in_primal_grad_and_vmap(
    kind: Any, remat: RematConfig
) -> None:
    """``scan(..., remat=...)`` matches ``jax.lax.scan`` in value, grad, and vmap."""
    with jax.enable_x64(True), jax.numpy_dtype_promotion("strict"):
        weights = jnp.array([[0.3, -0.2], [0.1, 0.4]], dtype=jnp.float64)
        xs = jnp.linspace(-0.5, 0.5, 12, dtype=jnp.float64).reshape(6, 2)
        init = jnp.array([0.5, -0.25], dtype=jnp.float64)

        def step(carry: jax.Array, x: jax.Array) -> tuple[jax.Array, jax.Array]:
            nxt = jnp.sin(jnp.dot(carry + x, weights))
            return nxt, nxt * nxt

        def ref_loss(c0: jax.Array) -> jax.Array:
            cf, ys = jax.lax.scan(step, c0, xs)
            return jnp.sum(cf) + jnp.sum(ys)

        def scan_loss(c0: jax.Array) -> jax.Array:
            checkpoints = 3 if kind == "checkpointed" else None
            cf, ys = scan(step, c0, xs, kind=kind, checkpoints=checkpoints, remat=remat)
            return jnp.sum(cf) + jnp.sum(ys)

        ref_val, ref_grad = jax.jit(jax.value_and_grad(ref_loss))(init)
        got_val, got_grad = jax.jit(jax.value_and_grad(scan_loss))(init)

        kappa_val = mixed_condition_number(ref_loss, init)
        kappa_grad = mixed_condition_number(jax.grad(ref_loss), init)
        assert_forward_error(got_val, ref_val, condition=kappa_val, what="scan remat primal")
        assert_forward_error(got_grad, ref_grad, condition=kappa_grad, what="scan remat grad")

        batch_init = jnp.stack([init, -0.5 * init])
        got_batch = jax.jit(jax.vmap(jax.grad(scan_loss)))(batch_init)
        ref_batch = jax.jit(jax.vmap(jax.grad(ref_loss)))(batch_init)
        assert_forward_error(got_batch, ref_batch, condition=kappa_grad, what="scan remat vmap")


def test_scan_checkpoint_name_tag_emits_host_offload_in_backward_jaxpr() -> None:
    """Tagging the input carry allows name-based offload policies to emit host transfers."""
    policy = build_remat_offload_policy(mode="state", checkpoint_names=("step_carry",))
    remat = RematConfig(policy=policy, checkpoint_name_tag="step_carry")

    def step(carry: jax.Array, x: jax.Array) -> tuple[jax.Array, None]:
        return jnp.sin(carry + x) * jnp.asarray(0.9, dtype=carry.dtype) + carry * jnp.asarray(
            0.1, dtype=carry.dtype
        ), None

    def loss(c0: jax.Array, xs: jax.Array) -> jax.Array:
        cf, _ = scan(step, c0, xs, kind="lax", remat=remat)
        return jnp.sum(cf * cf)

    c0 = jnp.ones((8,), dtype=jnp.float32)
    xs = jnp.ones((4, 8), dtype=jnp.float32)
    jaxpr_text = str(jax.make_jaxpr(jax.grad(loss))(c0, xs))
    assert "Host" in jaxpr_text or "pinned_host" in jaxpr_text
    assert "device_put" in jaxpr_text


def test_scan_remat_policy_changes_jaxpr_recomputation() -> None:
    """Positive control: ``dots_with_no_batch_dims_saveable`` avoids recomputing step dots."""
    weights = jnp.ones((4, 4), dtype=jnp.float32)
    xs = jnp.ones((4, 4), dtype=jnp.float32)
    init = jnp.ones((4,), dtype=jnp.float32)

    def step(carry: jax.Array, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        h = jnp.dot(carry + x, weights)
        nxt = jnp.sin(h)
        return nxt, nxt

    def run(c0: jax.Array, remat: RematConfig) -> jax.Array:
        cf, ys = scan(step, c0, xs, kind="lax", remat=remat)
        return jnp.sum(cf) + jnp.sum(ys)

    save_dots = str(
        jax.make_jaxpr(
            jax.grad(
                lambda c: run(
                    c,
                    RematConfig(policy=jax.checkpoint_policies.dots_with_no_batch_dims_saveable),
                )
            )
        )(init)
    )
    recompute_all = str(
        jax.make_jaxpr(
            jax.grad(lambda c: run(c, RematConfig(policy=jax.checkpoint_policies.nothing_saveable)))
        )(init)
    )
    assert save_dots.count("dot_general") < recompute_all.count("dot_general")
