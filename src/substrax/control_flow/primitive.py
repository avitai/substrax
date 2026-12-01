"""Primitives whose batching rule is derived by ``vmap``-ing their other rules.

``create_vprim`` defines a multiple-result primitive from an implementation, an abstract
evaluation, a JVP and a transpose rule written in JAX operations. Under ``vmap`` the primitive
binds ``vprim``, which applies ``jax.vmap`` to the same rules, so no batching rule is written.

Ported from ``patrick-kidger/equinox`` (``b112222``, Apache-2.0,
``equinox/internal/_primitive.py:291-475``).
"""

from __future__ import annotations

import functools as ft
from collections.abc import Callable
from typing import Any

import jax
import jax.core
import jax.extend.core
import jax.numpy as jnp
import jax.tree_util as jtu
from jax.interpreters import ad, batching, mlir

from substrax.typing import PyTree


_vprim_impl_registry: dict[jax.extend.core.Primitive, Callable[..., Any]] = {}
_vprim_abstract_eval_registry: dict[jax.extend.core.Primitive, Callable[..., Any]] = {}
_vprim_jvp_registry: dict[jax.extend.core.Primitive, Callable[..., Any]] = {}
_vprim_transpose_registry: dict[jax.extend.core.Primitive, Callable[..., Any]] = {}


def create_vprim(
    name: str,
    impl: Callable[..., Any],
    abstract_eval: Callable[..., Any],
    jvp: Callable[..., Any],
    transpose: Callable[..., Any],
) -> jax.extend.core.Primitive:
    """Create a multiple-result primitive whose batching rule ``vmap``s its other rules.

    Args:
        name: The primitive's name.
        impl: The implementation, in JAX operations; also its lowering.
        abstract_eval: The abstract evaluation rule.
        jvp: The JVP rule.
        transpose: The transpose rule.

    Returns:
        The primitive.
    """
    prim = jax.extend.core.Primitive(name)
    prim.multiple_results = True

    def batch_rule(
        axis_size: int,
        axis_name: PyTree,
        trace_type: PyTree,
        inputs: PyTree,
        batch_axes: PyTree,
        **params: PyTree,
    ) -> tuple[Any, Any]:
        """Bind unbatched, or delegate to ``vprim`` under a batch."""
        del trace_type
        if all(b is None for b in jtu.tree_leaves(batch_axes)):
            out = prim.bind(*inputs, **params)
            batch_axes_out = jtu.tree_map(lambda _: None, out)
        else:
            # delegates batching to `_vprim_p`
            out = _vprim_p.bind(
                *inputs,
                prim=prim,
                __axis_size=axis_size,
                __axis_name=axis_name,
                __batch_axes=batch_axes,
                params=tuple(params.items()),
            )
            batch_axes_out = jtu.tree_map(lambda _: 0, out)
        return out, batch_axes_out

    prim.def_impl(impl)
    prim.def_abstract_eval(abstract_eval)
    ad.primitive_jvps[prim] = jvp
    ad.primitive_transposes[prim] = transpose
    batching.axis_primitive_batchers[prim] = batch_rule
    mlir.register_lowering(prim, mlir.lower_fun(impl, multiple_results=True))
    _vprim_impl_registry[prim] = impl
    _vprim_abstract_eval_registry[prim] = abstract_eval
    _vprim_jvp_registry[prim] = jvp
    _vprim_transpose_registry[prim] = transpose
    return prim


def _vprim_impl(
    *inputs: PyTree,
    prim: jax.extend.core.Primitive,
    __axis_size: int,
    __axis_name: PyTree,
    __batch_axes: PyTree,
    params: tuple[tuple[str, Any], ...],
) -> PyTree:
    """``vmap`` the primitive's implementation."""
    impl = ft.partial(_vprim_impl_registry[prim], **dict(params))
    impl = jax.vmap(impl, in_axes=__batch_axes, axis_size=__axis_size, axis_name=__axis_name)
    return impl(*inputs)


def _unmapped_aval(axis_size: int, axis_name: PyTree, axis: int, aval: PyTree) -> PyTree:
    """The aval with the batch axis added."""
    del axis_name
    return jax.extend.core.unmapped_aval(axis_size, axis, aval)


def _vprim_abstract_eval(
    *inputs: PyTree,
    prim: jax.extend.core.Primitive,
    __axis_size: int,
    __axis_name: PyTree,
    __batch_axes: PyTree,
    params: tuple[tuple[str, Any], ...],
) -> list[Any]:
    """Evaluate per element and add the batch axis."""
    assert len(inputs) == len(__batch_axes)  # noqa: S101  # the reference's invariant
    inputs_ = [
        jax.extend.core.mapped_aval(__axis_size, b, x)
        for x, b in zip(inputs, __batch_axes, strict=False)
    ]
    abstract_eval = _vprim_abstract_eval_registry[prim]
    outs = abstract_eval(*inputs_, **dict(params))
    return [_unmapped_aval(__axis_size, __axis_name, 0, x) for x in outs]


def _resolve_zeros_t(tangent: PyTree, batch_axis: PyTree) -> PyTree:
    """A symbolic zero tangent without its batch axis."""
    if type(tangent) is ad.Zero and isinstance(batch_axis, int):
        aval = tangent.aval
        # Also accepts ConcreteArrays
        if not isinstance(aval, jax.core.ShapedArray):
            raise NotImplementedError(
                "vprim only currently supports ShapedArrays for symbolic zeros"
            )
        shape = aval.shape[:batch_axis] + aval.shape[batch_axis + 1 :]
        return ad.Zero(jax.core.ShapedArray(shape, aval.dtype))
    return tangent


def _resolve_zeros_b(tangent: PyTree, batch_axis: PyTree) -> PyTree:
    """No batch axis for a symbolic zero tangent."""
    if type(tangent) is ad.Zero:
        return None
    return batch_axis


def _vprim_jvp(
    primals: PyTree,
    tangents: PyTree,
    *,
    prim: jax.extend.core.Primitive,
    __axis_size: int,
    __axis_name: PyTree,
    __batch_axes: PyTree,
    params: tuple[tuple[str, Any], ...],
) -> PyTree:
    """``vmap`` the primitive's JVP rule."""
    assert len(primals) == len(__batch_axes)  # noqa: S101  # the reference's invariant
    assert len(tangents) == len(__batch_axes)  # noqa: S101  # the reference's invariant
    tangents = [_resolve_zeros_t(t, b) for t, b in zip(tangents, __batch_axes, strict=False)]
    batch_axes_t = [_resolve_zeros_b(t, b) for t, b in zip(tangents, __batch_axes, strict=False)]
    jvp = ft.partial(_vprim_jvp_registry[prim], **dict(params))
    jvp = jax.vmap(
        jvp,
        in_axes=(__batch_axes, batch_axes_t),
        axis_size=__axis_size,
        axis_name=__axis_name,
    )
    return jvp(primals, tangents)


def _resolve_undefined_i(input_: PyTree, batch_axis: PyTree) -> PyTree:
    """An undefined primal without its batch axis."""
    if type(input_) is ad.UndefinedPrimal and isinstance(batch_axis, int):
        aval = input_.aval
        # Also accepts ConcreteArrays
        if not isinstance(aval, jax.core.ShapedArray):
            raise NotImplementedError(
                "vprim only currently supports ShapedArrays for undefined primals"
            )
        shape = aval.shape[:batch_axis] + aval.shape[batch_axis + 1 :]
        return ad.UndefinedPrimal(jax.core.ShapedArray(shape, aval.dtype))
    return input_


def _resolve_undefined_b(input_: PyTree, batch_axis: PyTree) -> PyTree:
    """No batch axis for an undefined primal."""
    if type(input_) is ad.UndefinedPrimal:
        return None
    return batch_axis


def _vprim_transpose(
    cts: PyTree,
    *inputs: PyTree,
    prim: jax.extend.core.Primitive,
    __axis_size: int,
    __axis_name: PyTree,
    __batch_axes: PyTree,
    params: tuple[tuple[str, Any], ...],
) -> PyTree:
    """``vmap`` the primitive's transpose rule."""
    mapped_inputs = [_resolve_undefined_i(i, b) for i, b in zip(inputs, __batch_axes, strict=False)]
    batch_axes = [_resolve_undefined_b(i, b) for i, b in zip(inputs, __batch_axes, strict=False)]

    def _transpose(*_inputs: PyTree) -> tuple[Any, ...]:
        """The transpose, with ``None`` for each symbolic zero."""
        _outputs = _vprim_transpose_registry[prim](*_inputs, **dict(params))
        # `Zero` is not a JAX type -- it's an internal AD thing -- so we shouldn't pass
        # it across the `vmap` boundary. In particular JAX won't apply the out batch
        # axis to it.
        # JAX allows for returning `None` to indicate no cotangent, so we use that
        # instead, which is compatible with both `vmap` and `out_axes`.
        return tuple(None if type(o) is ad.Zero else o for o in _outputs)

    transpose = jax.vmap(
        _transpose,
        in_axes=(0, *batch_axes),
        out_axes=__batch_axes,
        axis_size=__axis_size,
        axis_name=__axis_name,
    )
    if prim.multiple_results:
        cts = tuple(None if type(c) is ad.Zero else c for c in cts)
    else:
        cts = None if type(cts) is ad.Zero else cts
    outputs = transpose(cts, *mapped_inputs)
    _check_transpose_outputs(inputs, outputs)
    return outputs


def _check_transpose_outputs(inputs: PyTree, outputs: PyTree) -> None:
    """Assert each cotangent is for an undefined primal of its shape."""
    assert len(inputs) == len(outputs)  # noqa: S101  # the reference's invariant
    for i, o in zip(inputs, outputs, strict=False):
        if o is not None:
            # Can't have cotangents on defined variables I think? The point of an
            # `UndefinedPrimal` is to declare what you want cotangents with respect to.
            assert type(i) is ad.UndefinedPrimal  # noqa: S101  # the reference's invariant
            # We've filtered out all other avals above, with a `NotImplementedError` if
            # required.
            assert isinstance(i.aval, jax.core.ShapedArray)  # noqa: S101  # the reference's
            assert i.aval.shape == jnp.shape(o)  # noqa: S101  # the reference's invariant


# _vprim_p is itself a vprim!
_vprim_p = create_vprim("vprim", _vprim_impl, _vprim_abstract_eval, _vprim_jvp, _vprim_transpose)
