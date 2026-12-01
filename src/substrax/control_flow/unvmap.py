"""Reductions that ignore batch dimensions: ``unvmap_any``, ``unvmap_all`` and ``unvmap_max``.

Under ``jax.vmap`` each reduces over the batch as well, so its result is unbatched: the same
for every batch element. Outside ``vmap`` each is the plain ``jnp`` reduction.

Ported from ``patrick-kidger/equinox`` (``b112222``, Apache-2.0, ``equinox/_unvmap.py:1-103``).
"""

from typing import cast

import jax
import jax.core
import jax.extend.core
import jax.numpy as jnp
from jax.interpreters import batching, mlir

from substrax.typing import PyTree


# unvmap_all

unvmap_all_p = jax.extend.core.Primitive("unvmap_all")


def unvmap_all(x: PyTree) -> jax.Array:
    """Return ``jnp.all(x)``, reducing over any batch dimensions too.

    Args:
        x: A boolean array-like of any shape.

    Returns:
        A boolean scalar, unbatched under ``jax.vmap``.
    """
    return cast(jax.Array, unvmap_all_p.bind(x))


def _unvmap_all_impl(x: PyTree) -> jax.Array:
    """``jnp.all``."""
    return jnp.all(x)


def _unvmap_all_abstract_eval(x: PyTree) -> jax.core.ShapedArray:
    """A boolean scalar."""
    del x
    return jax.core.ShapedArray(shape=(), dtype=jax.numpy.bool_.dtype)


def _unvmap_all_batch(x: PyTree, batch_axes: PyTree) -> tuple[jax.Array, None]:
    """Reduce over the batch too, leaving the result unbatched."""
    del batch_axes
    (x,) = x
    return unvmap_all(x), None


unvmap_all_p.def_impl(_unvmap_all_impl)
unvmap_all_p.def_abstract_eval(_unvmap_all_abstract_eval)
batching.primitive_batchers[unvmap_all_p] = _unvmap_all_batch
mlir.register_lowering(
    unvmap_all_p,
    mlir.lower_fun(_unvmap_all_impl, multiple_results=False),
)

# unvmap_any

unvmap_any_p = jax.extend.core.Primitive("unvmap_any")


def unvmap_any(x: PyTree) -> jax.Array:
    """Return ``jnp.any(x)``, reducing over any batch dimensions too.

    Args:
        x: A boolean array-like of any shape.

    Returns:
        A boolean scalar, unbatched under ``jax.vmap``.
    """
    return cast(jax.Array, unvmap_any_p.bind(x))


def _unvmap_any_impl(x: PyTree) -> jax.Array:
    """``jnp.any``."""
    return jnp.any(x)


def _unvmap_any_abstract_eval(x: PyTree) -> jax.core.ShapedArray:
    """A boolean scalar."""
    del x
    return jax.core.ShapedArray(shape=(), dtype=jax.numpy.bool_.dtype)


def _unvmap_any_batch(x: PyTree, batch_axes: PyTree) -> tuple[jax.Array, None]:
    """Reduce over the batch too, leaving the result unbatched."""
    del batch_axes
    (x,) = x
    return unvmap_any(x), None


unvmap_any_p.def_impl(_unvmap_any_impl)
unvmap_any_p.def_abstract_eval(_unvmap_any_abstract_eval)
batching.primitive_batchers[unvmap_any_p] = _unvmap_any_batch
mlir.register_lowering(
    unvmap_any_p,
    mlir.lower_fun(_unvmap_any_impl, multiple_results=False),
)

# unvmap_max

unvmap_max_p = jax.extend.core.Primitive("unvmap_max")


def unvmap_max(x: PyTree) -> jax.Array:
    """Return ``jnp.max(x)``, reducing over any batch dimensions too.

    Args:
        x: An integer array-like of any shape.

    Returns:
        A scalar of ``x``'s dtype, unbatched under ``jax.vmap``.
    """
    return cast(jax.Array, unvmap_max_p.bind(x))


def _unvmap_max_impl(x: PyTree) -> jax.Array:
    """``jnp.max``."""
    return jnp.max(x)


def _unvmap_max_abstract_eval(x: PyTree) -> jax.core.ShapedArray:
    """A scalar of the input's dtype."""
    return jax.core.ShapedArray(shape=(), dtype=x.dtype)


def _unvmap_max_batch(x: PyTree, batch_axes: PyTree) -> tuple[jax.Array, None]:
    """Reduce over the batch too, leaving the result unbatched."""
    del batch_axes
    (x,) = x
    return unvmap_max(x), None


unvmap_max_p.def_impl(_unvmap_max_impl)
unvmap_max_p.def_abstract_eval(_unvmap_max_abstract_eval)
batching.primitive_batchers[unvmap_max_p] = _unvmap_max_batch
mlir.register_lowering(
    unvmap_max_p,
    mlir.lower_fun(_unvmap_max_impl, multiple_results=False),
)
