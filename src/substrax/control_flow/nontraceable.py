"""Identity operations that assert a value is never batched, differentiated or transformed.

``nontraceable`` raises under any transform, ``nondifferentiable`` under differentiation,
``nondifferentiable_backward`` under reverse-mode differentiation, and ``nonbatchable`` under
``vmap`` (or, with ``allow_constant_across_batch``, under ``vmap`` of a non-constant batch).

Ported from ``patrick-kidger/equinox`` (``b112222``, Apache-2.0,
``equinox/internal/_nontraceable.py:1-181``).
"""

from __future__ import annotations

import functools as ft
from collections.abc import Callable
from typing import Any

import jax
import jax.extend.core
import jax.numpy as jnp
import jax.tree_util as jtu
from jax.interpreters import ad, batching, mlir

from substrax.control_flow.errors import error_if
from substrax.control_flow.trees import combine, is_array, partition
from substrax.typing import PyTree


def _nontraceable_impl(x: PyTree, *, name: str) -> PyTree:
    """Return ``x``."""
    del name
    return x


def _make_error(opname: str) -> Callable[..., Any]:
    """A rule that raises, naming the transform."""

    def _error(*args: PyTree, name: str) -> PyTree:
        """Raise: the operation was transformed."""
        del args
        raise RuntimeError(f"Detected {opname} of {name}")

    return _error


nontraceable_p = jax.extend.core.Primitive("nontraceable")
nontraceable_p.def_impl(_nontraceable_impl)
nontraceable_p.def_abstract_eval(_nontraceable_impl)
ad.primitive_jvps[nontraceable_p] = _make_error("differentiation")
ad.primitive_transposes[nontraceable_p] = _make_error("transposition")
batching.primitive_batchers[nontraceable_p] = _make_error("batching")
mlir.register_lowering(nontraceable_p, mlir.lower_fun(_nontraceable_impl, multiple_results=False))


def nontraceable(x: PyTree, *, name: str = "nontraceable operation") -> PyTree:
    """Return ``x``, raising if it is transformed in any way (``jax.grad``, ``jax.vmap``, ...).

    Useful at the end of a higher-order primitive's ``impl`` rule, to check that no other
    tracers were captured by closure.

    Args:
        x: Any pytree; its arrays are guarded and its other leaves pass through.
        name: Names the operation in the error.

    Returns:
        ``x``.
    """
    dynamic, static = partition(x, is_array)
    bind = ft.partial(nontraceable_p.bind, name=name)
    dynamic = jtu.tree_map(bind, dynamic)
    return combine(dynamic, static)


nondifferentiable_backward_p = jax.extend.core.Primitive("nondifferentiable_backward")


def _nondifferentiable_backward_batch(
    x: PyTree, batch_axes: PyTree, *, msg: str, symbolic: bool
) -> tuple[Any, Any]:
    """Batch the guarded value, keeping the guard."""
    (x,) = x
    (batch_axes,) = batch_axes
    return nondifferentiable_backward(x, msg=msg, symbolic=symbolic), batch_axes


def _nondifferentiable_backward_jvp(
    primals: PyTree, tangents: PyTree, *, msg: str, symbolic: bool
) -> tuple[Any, Any]:
    """Guard the primal and the tangent alike."""
    (primals,) = primals
    (tangents,) = tangents
    primal_out = nondifferentiable_backward(primals, msg=msg, symbolic=symbolic)
    tangent_out = nondifferentiable_backward(tangents, msg=msg, symbolic=symbolic)
    return primal_out, tangent_out


def _nondifferentiable_backward_transpose(
    cts_in: PyTree, _: PyTree, *, msg: str, symbolic: bool
) -> PyTree:
    """Refuse any cotangent that is not a zero."""
    if isinstance(cts_in, ad.Zero):
        return ad.Zero  # the class, not an instance
    if symbolic:
        raise RuntimeError(msg)
    # Unfortunately there are legitimate cases where we get all-zero
    # non-symbolic cotangents, so we have to use a runtime error here instead of
    # just erroring at trace time.
    # This happens when doing something like:
    #
    # x = nondifferentiable_backward(x)
    # x, y = lax.cond(pred, lambda: (x, y), lambda: (x+1, y+1))
    # return y
    return [error_if(cts_in, (cts_in != 0).any(), msg)]


def _nondifferentiable_backward_impl(x: PyTree, *, msg: str, symbolic: bool) -> PyTree:
    """Return ``x``."""
    del msg, symbolic
    return x


nondifferentiable_backward_p.def_impl(_nondifferentiable_backward_impl)
nondifferentiable_backward_p.def_abstract_eval(_nondifferentiable_backward_impl)
ad.primitive_jvps[nondifferentiable_backward_p] = _nondifferentiable_backward_jvp
ad.primitive_transposes[nondifferentiable_backward_p] = _nondifferentiable_backward_transpose
batching.primitive_batchers[nondifferentiable_backward_p] = _nondifferentiable_backward_batch
mlir.register_lowering(
    nondifferentiable_backward_p,
    mlir.lower_fun(_nondifferentiable_backward_impl, multiple_results=False),
)


def nondifferentiable_backward(
    x: PyTree,
    name: str | None = None,
    msg: str | None = None,
    symbolic: bool = True,
) -> PyTree:
    """Return ``x``, raising if it is differentiated in reverse mode.

    Args:
        x: Any pytree; its arrays are guarded and its other leaves pass through.
        name: Names the operation in the default message.
        msg: The error message, replacing the default.
        symbolic: Raise at trace time on any cotangent that is not a symbolic zero. With
            ``False``, raise at run time on a nonzero cotangent instead.

    Returns:
        ``x``.
    """
    dynamic, static = partition(x, is_array)
    flat, treedef = jtu.tree_flatten(dynamic)
    if msg is None:
        if name is None:
            name = "This operation"
        msg = f"Unexpected cotangent. {name} cannot be reverse-mode autodifferentiated."
    bind = ft.partial(nondifferentiable_backward_p.bind, msg=msg, symbolic=symbolic)
    flat = map(bind, flat)
    return combine(jtu.tree_unflatten(treedef, flat), static)


def _cannot_batch(
    x: PyTree, b: PyTree, *, msg: str, allow_constant_across_batch: bool
) -> tuple[Any, Any]:
    """Refuse a batch, or unbatch one that is constant if allowed."""
    (x,) = x
    (b,) = b
    if b is None:
        return x, b
    if allow_constant_across_batch:
        x = error_if(x, jnp.min(x, axis=b) != jnp.max(x, axis=b), msg)
        return jnp.take(x, 0, axis=b), None
    raise ValueError(msg)


def _nonbatchable_impl(x: PyTree, *, msg: str, allow_constant_across_batch: bool) -> PyTree:
    """Return ``x``."""
    del msg, allow_constant_across_batch
    return x


nonbatchable_p = jax.extend.core.Primitive("nonbatchable")
nonbatchable_p.def_impl(_nonbatchable_impl)
nonbatchable_p.def_abstract_eval(_nonbatchable_impl)
batching.primitive_batchers[nonbatchable_p] = _cannot_batch
mlir.register_lowering(nonbatchable_p, mlir.lower_fun(_nonbatchable_impl, multiple_results=False))


def nonbatchable(
    x: PyTree,
    *,
    name: str | None = None,
    msg: str | None = None,
    allow_constant_across_batch: bool = False,
) -> PyTree:
    """Return ``x``, raising at trace time if it is batched.

    Args:
        x: Any pytree; its arrays are guarded and its other leaves pass through.
        name: Names the operation in the default message.
        msg: The error message, replacing the default.
        allow_constant_across_batch: Accept a batch whose elements are all equal, checked at
            run time, and unbatch it.

    Returns:
        ``x``.
    """
    dynamic, static = partition(x, is_array)
    flat, treedef = jtu.tree_flatten(dynamic)
    if msg is None:
        if name is None:
            name = "This operation"
        if allow_constant_across_batch:
            msg = (
                f"Nonconstant batch. {name} has received a batch of values that were "
                "expected to be constant. This is probably an internal error in the "
                "library you are using."
            )
        else:
            msg = (
                f"Unexpected batch tracer. {name} cannot be vmap'd. This is probably "
                "an internal error in the library you are using."
            )
    bind = ft.partial(
        nonbatchable_p.bind,
        msg=msg,
        allow_constant_across_batch=allow_constant_across_batch,
    )
    flat = map(bind, flat)
    return combine(jtu.tree_unflatten(treedef, flat), static)
