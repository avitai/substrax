"""Helpers shared by the control-flow tests.

Ported from ``patrick-kidger/equinox`` (``b112222``, Apache-2.0, ``tests/helpers.py:29-32``),
with ``eqx.nn.MLP`` replaced by an ``nnx`` MLP of the same layout and the filtered transforms the
tests use replaced by their partition-and-combine equivalents over ``jax.jit`` and ``jax.grad``.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from typing import Any

import jax
from flax import nnx

from substrax.control_flow.trees import combine, is_array, is_inexact_array, partition, tree_equal


def tree_allclose(x: Any, y: Any, *, rtol: float = 1e-5, atol: float = 1e-8) -> Any:
    """Whether two pytrees have the same structure, types, shapes, dtypes and close values."""
    if jax.default_backend() == "gpu":
        atol = 1e-3
    return tree_equal(x, y, typematch=True, rtol=rtol, atol=atol)


class MLP(nnx.Module):
    """A multilayer perceptron laid out as the reference's: ``depth + 1`` linear layers.

    ReLU between layers and none after the last, as ``eqx.nn.MLP(in_size, out_size,
    width_size, depth)`` builds.
    """

    def __init__(
        self, in_size: int, out_size: int, width_size: int, depth: int, *, rngs: nnx.Rngs
    ) -> None:
        sizes = [in_size] + [width_size] * depth + [out_size]
        self.layers = nnx.List([nnx.Linear(a, b, rngs=rngs) for a, b in itertools.pairwise(sizes)])

    def __call__(self, x: jax.Array) -> jax.Array:
        for layer in self.layers[:-1]:
            x = jax.nn.relu(layer(x))
        return self.layers[-1](x)


def filter_jit(fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
    """``jax.jit`` over the arrays of one pytree argument, the rest held static."""

    def wrapped(x: Any) -> Any:
        dynamic, static = partition(x, is_array)
        out_static: list[Any] = []

        def run(_dynamic: Any) -> Any:
            out = fn(combine(_dynamic, static))
            out_dynamic, _out_static = partition(out, is_array)
            out_static.append(_out_static)
            return out_dynamic

        out_dynamic = jax.jit(run)(dynamic)
        return combine(out_dynamic, out_static[0])

    return wrapped


def filter_grad(fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
    """``jax.grad`` with respect to the inexact arrays of one pytree argument."""

    def wrapped(x: Any) -> Any:
        dynamic, static = partition(x, is_inexact_array)
        return jax.grad(lambda _dynamic: fn(combine(_dynamic, static)))(dynamic)

    return wrapped
