"""Tests for ``nondifferentiable``, ``nondifferentiable_backward`` and ``nontraceable``.

Ported from ``patrick-kidger/equinox`` (``b112222``, Apache-2.0, ``tests/test_nontraceable.py``).
"""

from collections.abc import Callable
from typing import Any

import jax
import jax.extend.core
import jax.numpy as jnp
import jax.tree_util as jtu
import pytest
from _control_flow_helpers import filter_jit, MLP, tree_allclose
from flax import nnx

from substrax.control_flow import nondifferentiable, nondifferentiable_backward, nontraceable
from substrax.control_flow.trees import is_array


def test_nondiff():
    x = 1.0
    y = (jnp.array(1.0), object())
    assert tree_allclose(nondifferentiable(x), x)
    assert tree_allclose(jax.jit(nondifferentiable)(x), jnp.array(x))
    assert tree_allclose(nondifferentiable(y), y)
    assert tree_allclose(filter_jit(nondifferentiable)(y), y)

    with pytest.raises(RuntimeError):
        jax.jvp(nondifferentiable, (x,), (x,))
    with pytest.raises(RuntimeError):
        jax.jvp(jax.jit(nondifferentiable), (x,), (x,))


def test_nondiff_back():
    x = 1.0
    y = (jnp.array(1.0), object())
    assert tree_allclose(nondifferentiable_backward(x), x)
    assert tree_allclose(jax.jit(nondifferentiable_backward)(x), jnp.array(x))
    assert tree_allclose(nondifferentiable_backward(y), y)
    assert tree_allclose(filter_jit(nondifferentiable_backward)(y), y)

    x1, x2 = jax.jvp(nondifferentiable_backward, (x,), (x,))
    x3, x4 = jax.jvp(jax.jit(nondifferentiable_backward), (x,), (x,))
    assert tree_allclose(x1, x)
    assert tree_allclose(x2, x)
    assert tree_allclose(x3, jnp.array(x))
    assert tree_allclose(x4, jnp.array(x))

    with pytest.raises(RuntimeError):
        jax.grad(nondifferentiable_backward)(x)
    with pytest.raises(RuntimeError):
        jax.jit(jax.grad(nondifferentiable_backward))(x)


def test_nontraceable(getkey: Callable[[], jax.Array]):
    mlp = MLP(2, 2, 2, 2, rngs=nnx.Rngs(getkey()))
    static, dynamic = nnx.split(mlp)
    dynamic_batch = jtu.tree_map(lambda x: x[None], dynamic)
    dynamic_flat = jtu.tree_leaves(dynamic)
    dynamic_batch_flat = jtu.tree_leaves(dynamic)

    def run(dynamic: Any, static: Any):
        x = nnx.merge(static, dynamic)
        # Test passing static values through `nontraceable`.
        x = nontraceable(x)
        x = [jnp.sum(2 * x) for x in jtu.tree_leaves(x) if is_array(x)]
        return sum(x)

    run(dynamic, static)
    jax.jit(run, static_argnums=1)(dynamic, static)

    with pytest.raises(RuntimeError):
        jax.grad(run)(dynamic, static)
    with pytest.raises(RuntimeError):
        jax.jit(jax.grad(run), static_argnums=1)(dynamic, static)
    with pytest.raises(RuntimeError):
        jax.vmap(run, in_axes=(0, None))(dynamic_batch, static)

    jaxpr = jax.make_jaxpr(run, static_argnums=1)(dynamic, static)
    run2 = jax.extend.core.jaxpr_as_fun(jaxpr)

    run2(*dynamic_flat)
    jax.jit(run2)(*dynamic_flat)

    with pytest.raises(RuntimeError):
        jax.grad(run2)(*dynamic_flat)
    with pytest.raises(RuntimeError):
        jax.jit(jax.grad(run2))(*dynamic_flat)
    with pytest.raises(RuntimeError):
        jax.vmap(run2, in_axes=0)(*dynamic_batch_flat)
