"""Custom derivatives and closure conversion over arbitrary pytrees, for the loop family.

``filter_custom_vjp`` and ``filter_custom_jvp`` wrap ``jax.custom_vjp`` and ``jax.custom_jvp`` so
that arguments and outputs may be any pytree: arrays are split from everything else, inexact
arrays from exact ones, and symbolic zeros reach the rules as ``None``.
``filter_closure_convert`` hoists a function's closed-over arrays into its pytree, as
``jax.closure_convert`` does for floating-point ones. ``nondifferentiable`` is the identity and
raises if it is differentiated.

Ported from ``patrick-kidger/equinox`` (``b112222``, Apache-2.0, ``equinox/_ad.py:525-1115`` and
``equinox/_make_jaxpr.py:1-74``); only the parts the loop family uses.
"""

from __future__ import annotations

import functools as ft
import types
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, cast

import jax
import jax.core
import jax.extend.core
import jax.numpy as jnp
import jax.tree_util as jtu

from substrax.control_flow.trees import (
    combine,
    is_array,
    is_inexact_array,
    partition,
    Static,
    tree_equal,
)
from substrax.typing import PyTree


def _is_struct(x: PyTree) -> bool:
    """Whether ``x`` is traced by ``filter_make_jaxpr``: an array or a shape struct."""
    return is_array(x) or isinstance(x, jax.ShapeDtypeStruct)


#
# filter_make_jaxpr
#


def filter_make_jaxpr(
    fun: Callable[..., Any],
) -> Callable[..., tuple[jax.extend.core.ClosedJaxpr, PyTree, PyTree]]:
    """Return ``jax.make_jaxpr`` of ``fun`` for arguments and outputs that are any pytree.

    Arguments with a ``shape`` and ``dtype`` (arrays and ``jax.ShapeDtypeStruct``) are traced;
    everything else, Python numbers included, is held static.

    Args:
        fun: The function to trace, called as ``fun(*args, **kwargs)``.

    Returns:
        A function of example arguments returning the ``ClosedJaxpr``, the output's arrays as
        ``jax.ShapeDtypeStruct``, and the output's non-array leaves.
    """

    @ft.wraps(fun)
    def _make_jaxpr(
        *args: PyTree, **kwargs: PyTree
    ) -> tuple[jax.extend.core.ClosedJaxpr, PyTree, PyTree]:
        """Trace ``fun`` at the example arguments."""
        dynamic, static = partition((args, kwargs), _is_struct)
        dynamic_flat, dynamic_treedef = jtu.tree_flatten(dynamic)

        def _fn(*_dynamic_flat: PyTree) -> tuple[PyTree, Static]:
            """Call ``fun`` on the traced arrays and the static rest."""
            _dynamic = jtu.tree_unflatten(dynamic_treedef, _dynamic_flat)
            _args, _kwargs = combine(_dynamic, static)
            _out = fun(*_args, **_kwargs)
            _out_dynamic, _out_static = partition(_out, is_array)
            return _out_dynamic, Static.from_value(_out_static)

        jaxpr, out_struct = jax.make_jaxpr(_fn, return_shape=True)(*dynamic_flat)
        dynamic_out_struct, static_out = out_struct
        static_out = static_out.value
        return jaxpr, dynamic_out_struct, static_out

    return _make_jaxpr


#
# filter_closure_convert
#


# A flattened pytree: its leaves and its treedef (jax's treedef class is untyped).
type _FlatPyTree = tuple[tuple[Any, ...], Any]


def _flatten(pytree: PyTree) -> _FlatPyTree:
    """Flatten ``pytree`` into a hashable leaves tuple and its treedef."""
    leaves, treedef = jtu.tree_flatten(pytree)
    return tuple(leaves), treedef


def _unflatten(flat_pytree: _FlatPyTree) -> PyTree:
    """Rebuild a pytree flattened by ``_flatten``."""
    leaves, treedef = flat_pytree
    return jtu.tree_unflatten(treedef, leaves)


def _strip_weak_dtype(tree: PyTree) -> PyTree:
    """Replace each struct with one that has no weak dtype."""
    return jtu.tree_map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=x.sharding), tree)


def _check_closure_convert_input(
    in_dynamic_struct: _FlatPyTree, in_static: _FlatPyTree, args: PyTree, kwargs: PyTree
) -> PyTree:
    """Refuse a call whose arguments differ from the example's."""
    self_in_dynamic_struct = _unflatten(in_dynamic_struct)
    self_in_static = _unflatten(in_static)
    in_dynamic, in_static_ = partition((args, kwargs), is_array)
    in_dynamic_struct_ = _strip_weak_dtype(jax.eval_shape(lambda: in_dynamic))
    # `is` because `tree_equal` may return a tracer
    if tree_equal(in_dynamic_struct_, self_in_dynamic_struct) is not True:
        raise ValueError(
            "Closure-converted function called with different dynamic arguments to "
            "the example arguments provided:\n\n"
            f"Called with: {in_dynamic!r}\n\n"
            f"Closure-converted with: {self_in_dynamic_struct!r}"
        )
    if tree_equal(in_static_, self_in_static) is not True:
        raise ValueError(
            "Closure-converted function called with different static arguments to "
            "the example arguments provided:\n\n"
            f"Called with: {in_static_!r}\n\n"
            f"Closure-converted with: {self_in_static!r}"
        )
    return in_dynamic


@jtu.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class _TrivialClosureConvert:
    """A closure-converted function that closes over nothing."""

    fn: Callable[..., Any]
    in_dynamic_struct: _FlatPyTree = field(metadata={"static": True})
    in_static: _FlatPyTree = field(metadata={"static": True})

    def __call__(self, *args: PyTree, **kwargs: PyTree) -> PyTree:
        # unused output
        _ = _check_closure_convert_input(self.in_dynamic_struct, self.in_static, args, kwargs)
        return self.fn(*args, **kwargs)


@jtu.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class _ClosureConvert:
    """A closure-converted function: its jaxpr and closed-over constants."""

    # `jaxpr` is a leaf, not static, so that it is visible to jaxpr-rewriting passes.
    jaxpr: jax.extend.core.Jaxpr
    consts: PyTree  # Captured in the PyTree structure of _ClosureConvert
    in_dynamic_struct: _FlatPyTree = field(metadata={"static": True})
    out_dynamic_struct: _FlatPyTree = field(metadata={"static": True})
    in_static: _FlatPyTree = field(metadata={"static": True})
    out_static: _FlatPyTree = field(metadata={"static": True})

    def __call__(self, *args: PyTree, **kwargs: PyTree) -> PyTree:
        in_dynamic = _check_closure_convert_input(
            self.in_dynamic_struct, self.in_static, args, kwargs
        )
        in_dynamic_flat = jtu.tree_leaves(in_dynamic)
        out_dynamic_flat = jax.core.eval_jaxpr(self.jaxpr, self.consts, *in_dynamic_flat)
        self_out_dynamic_struct = _unflatten(self.out_dynamic_struct)
        self_out_static = _unflatten(self.out_static)
        out_dynamic_struct_flat, out_dynamic_treedef = jtu.tree_flatten(self_out_dynamic_struct)
        assert len(out_dynamic_flat) == len(out_dynamic_struct_flat)  # noqa: S101  # reference
        for o1, o2 in zip(out_dynamic_flat, out_dynamic_struct_flat, strict=False):
            assert jnp.shape(o1) == o2.shape  # noqa: S101  # the reference's invariant
            assert jnp.result_type(o1) == jnp.result_type(o2)  # noqa: S101  # the reference's
        out = jtu.tree_unflatten(out_dynamic_treedef, out_dynamic_flat)
        return combine(out, self_out_static)


def filter_closure_convert[**P, T](
    fn: Callable[P, T], *args: PyTree, **kwargs: PyTree
) -> Callable[P, T]:
    """Return ``fn`` with every closed-over array hoisted into the result's pytree.

    As ``jax.closure_convert``, but for functions taking and returning any pytree, and hoisting
    all JAX arrays (not only floating-point ones). Use it before crossing an API boundary such
    as ``jax.custom_vjp`` or a primitive's rule, so closed-over tracers become explicit leaves.

    Args:
        fn: The function, called as ``fn(*args, **kwargs)``.
        *args: Example positional arguments. Arrays are replaced by tracers; Python numbers are
            passed as they are.
        **kwargs: Example keyword arguments, likewise.

    Returns:
        A callable taking the same arguments, whose pytree holds ``fn``'s closed-over tracers.
    """
    in_dynamic, in_static = partition((args, kwargs), _is_struct)
    # Strip `weak_dtype`, treating every dtype as non-weak, as the reference does.
    in_dynamic_struct = _flatten(_strip_weak_dtype(jax.eval_shape(lambda: in_dynamic)))
    in_static_flat = _flatten(in_static)
    if isinstance(fn, types.FunctionType) and fn.__closure__ is None:
        # In this case, it's not possible to have any closed-over tracers.
        # Skip jaxpr tracing for efficiency.
        trivial = _TrivialClosureConvert(
            fn=fn, in_dynamic_struct=in_dynamic_struct, in_static=in_static_flat
        )
        return cast(Callable[P, T], trivial)
    closed_jaxpr, out_dynamic_struct, out_static = filter_make_jaxpr(fn)(*args, **kwargs)
    closure_converted = _ClosureConvert(
        jaxpr=closed_jaxpr.jaxpr,
        consts=closed_jaxpr.consts,
        in_dynamic_struct=in_dynamic_struct,
        out_dynamic_struct=_flatten(out_dynamic_struct),
        in_static=in_static_flat,
        out_static=_flatten(out_static),
    )
    return cast(Callable[P, T], closure_converted)


#
# filter_custom_jvp
#


def _drop_nondiff(tangent: PyTree, primal: PyTree) -> PyTree:
    """``None`` for a symbolic-zero or non-inexact tangent, else the tangent."""
    if isinstance(tangent, jax.custom_derivatives.SymbolicZero):
        return None
    if jnp.issubdtype(jnp.result_type(primal), jnp.inexact):
        # Work around JAX issue #16000
        return tangent
    return None


def _is_none(x: PyTree) -> bool:
    """Whether ``x`` is ``None``."""
    return x is None


def _none_to_zero(ct: PyTree, x: PyTree) -> PyTree:
    """A symbolic zero for a ``None`` cotangent of an array."""
    if ct is None:
        if x is None:
            return None
        aval = jax.typeof(x).to_tangent_aval()
        return jax.custom_derivatives.SymbolicZero(aval)
    return ct


class filter_custom_jvp:  # noqa: N801  # the reference's name, used as a decorator
    """``jax.custom_jvp`` over arguments that are any pytree.

    Arguments are split automatically into differentiable and nondifferentiable: anything but
    a floating-point array is nondifferentiable, and floating-point arrays that are not
    differentiated have a symbolic zero tangent. The rule receives ``None`` as the tangent of
    each of these. Keyword arguments are always nondifferentiable. Outputs must be JAX types.
    """

    def __init__(self, fn: Callable[..., Any]) -> None:
        """Wrap ``fn``.

        Args:
            fn: The primal function.
        """

        def fn_wrapper(static: PyTree, dynamic: PyTree) -> PyTree:
            args, kwargs = combine(dynamic, static)
            return fn(*args, **kwargs)

        self.fn = jax.custom_jvp(fn_wrapper, nondiff_argnums=(0,))

    def def_jvp(  # noqa: DOC502  # raised by the wrapped rule when differentiated
        self, fn_jvp: Callable[..., tuple[Any, Any]]
    ) -> None:
        """Define the JVP rule ``fn_jvp(primals, tangents, **kwargs) -> (out, t_out)``.

        Args:
            fn_jvp: The rule. ``primals`` and ``tangents`` are the positional arguments, with
                ``None`` for each symbolic zero tangent; a ``None`` in ``t_out`` is a symbolic
                zero.

        Raises:
            ValueError: At differentiation time, if a keyword argument has a tangent.
        """

        def fn_jvp_wrapper(static: PyTree, dynamic: PyTree, tangents: PyTree) -> tuple[Any, Any]:
            """Call the rule on pytree primals and tangents."""
            (dynamic,) = dynamic
            (tangents,) = tangents
            t_args, t_kwargs = jtu.tree_map(_drop_nondiff, tangents, dynamic)
            if len(jtu.tree_leaves(t_kwargs)) > 0:
                raise ValueError("Received keyword tangent")
            args, kwargs = combine(dynamic, static)
            out, t_out = fn_jvp(args, t_args, **kwargs)
            t_out = jtu.tree_map(_none_to_zero, t_out, out, is_leaf=_is_none)
            return out, t_out

        self.fn.defjvp(fn_jvp_wrapper, symbolic_zeros=True)

    def __call__(self, *args: PyTree, **kwargs: PyTree) -> PyTree:
        """Call the wrapped function."""
        dynamic, static = partition((args, kwargs), is_array)
        return self.fn(static, dynamic)


#
# nondifferentiable
#


def _nondifferentiable_impl(msg: str, x: PyTree) -> PyTree:
    """Return ``x``."""
    del msg
    return x


def _nondifferentiable_jvp(msg: str, primals: PyTree, tangents: PyTree) -> PyTree:
    """Raise ``msg``: differentiation was attempted."""
    del primals, tangents
    raise RuntimeError(msg)


_nondifferentiable = jax.custom_jvp(_nondifferentiable_impl, nondiff_argnums=(0,))
_nondifferentiable.defjvp(_nondifferentiable_jvp)


def nondifferentiable(x: PyTree, *, name: str | None = None, msg: str | None = None) -> PyTree:
    """Return ``x``, raising if it is differentiated in forward or reverse mode.

    Args:
        x: Any pytree; its arrays are guarded and its other leaves pass through.
        name: Names the operation in the default message.
        msg: The error message, replacing the default.

    Returns:
        ``x``.
    """
    dynamic, static = partition(x, is_array)
    if msg is None:
        if name is None:
            name = "This operation"
        msg = f"Unexpected tangent. {name} cannot be autodifferentiated."
    dynamic = _nondifferentiable(msg, dynamic)
    return combine(dynamic, static)


#
# filter_custom_vjp
#


def _get_perturbed(x: PyTree) -> bool:
    """Whether a ``custom_vjp`` primal is perturbed."""
    assert type(x) is jax.custom_derivatives.CustomVJPPrimal  # noqa: S101  # the reference's
    return x.perturbed


def _get_value(x: PyTree) -> PyTree:
    """The value of a ``custom_vjp`` primal."""
    assert type(x) is jax.custom_derivatives.CustomVJPPrimal  # noqa: S101  # the reference's
    return x.value


def _get_value_assert_unperturbed(x: PyTree) -> PyTree:
    """The value of a ``custom_vjp`` primal that is unperturbed."""
    assert type(x) is jax.custom_derivatives.CustomVJPPrimal  # noqa: S101  # the reference's
    assert x.perturbed is False  # noqa: S101  # the reference's invariant
    return x.value


def _zero_to_none(ct: PyTree) -> PyTree:
    """``None`` for a symbolic-zero cotangent, else the cotangent."""
    if isinstance(ct, jax.custom_derivatives.SymbolicZero):
        return None
    return ct


class filter_custom_vjp:  # noqa: N801  # the reference's name, used as a decorator
    """``jax.custom_vjp`` over arguments that are any pytree, differentiated in the first.

    Usage::

        @filter_custom_vjp
        def fn(vjp_arg, *args, **kwargs):
            return out  # any pytree


        @fn.def_fwd
        def fn_fwd(perturbed, vjp_arg, *args, **kwargs):
            # `perturbed` has the structure of `vjp_arg`: True where a leaf is differentiated.
            return out, residuals


        @fn.def_bwd
        def fn_bwd(residuals, grad_obj, perturbed, vjp_arg, *args, **kwargs):
            # `grad_obj` is None where an output leaf was not differentiated.
            return grad_vjp_arg  # the structure of `vjp_arg`, None for no gradient

    Only ``vjp_arg`` receives a gradient; ``args`` and ``kwargs`` are nondifferentiable, and all
    forward inputs are available again on the backward pass.
    """

    def __init__(self, fn: Callable[..., Any]) -> None:
        """Wrap ``fn``.

        Args:
            fn: The primal function ``fn(vjp_arg, *args, **kwargs)``.
        """
        self.fn = fn
        self.fn_fwd: Callable[..., Any] | None = None
        self.fn_bwd: Callable[..., Any] | None = None
        self.fn_wrapped: PyTree = None

    def def_fwd(self, fn_fwd: Callable[..., Any]) -> None:
        """Define the forward rule ``fn_fwd(perturbed, vjp_arg, *args, **kwargs)``.

        Args:
            fn_fwd: Returns ``(out, residuals)``.
        """
        self.fn_fwd = fn_fwd
        if self.fn_bwd is not None:
            self._defvjp()

    def def_bwd(self, fn_bwd: Callable[..., Any]) -> None:
        """Define the backward rule ``fn_bwd(residuals, grad_out, perturbed, vjp_arg, ...)``.

        Args:
            fn_bwd: Returns the gradient of ``vjp_arg``.
        """
        self.fn_bwd = fn_bwd
        if self.fn_fwd is not None:
            self._defvjp()

    def _defvjp(self) -> None:
        """Build the ``jax.custom_vjp`` once both rules are defined."""

        def fn_wrapped(
            nonarray_vjp_arg: PyTree,
            nonarray_args_kwargs: PyTree,
            diff_array_vjp_arg: PyTree,
            nondiff_array_vjp_arg: PyTree,
            array_args_kwargs: PyTree,
        ) -> tuple[PyTree, PyTree, Static]:
            """The primal over the split arguments."""
            vjp_arg = combine(nonarray_vjp_arg, diff_array_vjp_arg, nondiff_array_vjp_arg)
            args, kwargs = combine(nonarray_args_kwargs, array_args_kwargs)
            out = self.fn(vjp_arg, *args, **kwargs)
            array_out, nonarray_out = partition(out, is_array)
            diff_array_out, nondiff_array_out = partition(array_out, is_inexact_array)
            return diff_array_out, nondiff_array_out, Static.from_value(nonarray_out)

        def fn_fwd_wrapped(
            nonarray_vjp_arg: PyTree,
            nonarray_args_kwargs: PyTree,
            diff_array_vjp_arg: PyTree,
            nondiff_array_vjp_arg: PyTree,
            array_args_kwargs: PyTree,
        ) -> tuple[Any, Any]:
            """The forward rule over the split arguments."""
            assert self.fn_fwd is not None  # noqa: S101  # the reference's invariant
            nonarray_perturbed = jtu.tree_map(lambda _: False, nonarray_vjp_arg)
            nondiff_array_perturbed = jtu.tree_map(lambda _: False, nondiff_array_vjp_arg)
            diff_array_perturbed = jtu.tree_map(_get_perturbed, diff_array_vjp_arg)
            perturbed = combine(nonarray_perturbed, nondiff_array_perturbed, diff_array_perturbed)
            diff_array_vjp_arg = jtu.tree_map(_get_value, diff_array_vjp_arg)
            nondiff_array_vjp_arg = jtu.tree_map(
                _get_value_assert_unperturbed, nondiff_array_vjp_arg
            )
            array_args_kwargs = jtu.tree_map(_get_value_assert_unperturbed, array_args_kwargs)
            vjp_arg = combine(nonarray_vjp_arg, diff_array_vjp_arg, nondiff_array_vjp_arg)
            args, kwargs = combine(nonarray_args_kwargs, array_args_kwargs)
            out, residuals = self.fn_fwd(perturbed, vjp_arg, *args, **kwargs)
            array_out, nonarray_out = partition(out, is_array)
            array_residuals, nonarray_residuals = partition(residuals, is_array)
            diff_array_out, nondiff_array_out = partition(array_out, is_inexact_array)
            out = diff_array_out, nondiff_array_out, Static.from_value(nonarray_out)
            return out, (
                array_residuals,
                Static.from_value(nonarray_residuals),
                diff_array_vjp_arg,
                nondiff_array_vjp_arg,
                array_args_kwargs,
                perturbed,
            )

        def fn_bwd_wrapped(
            nonarray_vjp_arg: PyTree,
            nonarray_args_kwargs: PyTree,
            residuals: PyTree,
            grad_out: PyTree,
        ) -> tuple[Any, None, None]:
            """The backward rule over the split arguments."""
            assert self.fn_bwd is not None  # noqa: S101  # the reference's invariant
            (
                array_residuals,
                nonarray_residuals,
                diff_array_vjp_arg,
                nondiff_array_vjp_arg,
                array_args_kwargs,
                perturbed,
            ) = residuals
            residuals = combine(array_residuals, nonarray_residuals.value)
            vjp_arg = combine(nonarray_vjp_arg, diff_array_vjp_arg, nondiff_array_vjp_arg)
            args, kwargs = combine(nonarray_args_kwargs, array_args_kwargs)
            grad_diff_array_out, _, _ = grad_out
            grad_diff_array_out = jtu.tree_map(_zero_to_none, grad_diff_array_out)
            out = self.fn_bwd(residuals, grad_diff_array_out, perturbed, vjp_arg, *args, **kwargs)
            if jtu.tree_structure(out, is_leaf=_is_none) != jtu.tree_structure(
                diff_array_vjp_arg, is_leaf=_is_none
            ):
                raise RuntimeError(
                    "custom_vjp gradients must have the same structure as "
                    "`filter(vjp_arg, is_inexact_array)`, where "
                    "`vjp_arg` is the first argument used in the forward pass."
                )
            out = jtu.tree_map(_none_to_zero, out, diff_array_vjp_arg, is_leaf=_is_none)
            # None is the gradient through nondiff_array_vjp_arg and array_args_kwargs
            return out, None, None

        wrapped = jax.custom_vjp(fn_wrapped, nondiff_argnums=(0, 1))
        wrapped.defvjp(fn_fwd_wrapped, fn_bwd_wrapped, symbolic_zeros=True)
        self.fn_wrapped = wrapped

    def __call__(self, vjp_arg: PyTree, /, *args: PyTree, **kwargs: PyTree) -> PyTree:
        """Call the wrapped function.

        Args:
            vjp_arg: The argument differentiated through.
            *args: Nondifferentiable positional arguments.
            **kwargs: Nondifferentiable keyword arguments.

        Returns:
            The wrapped function's output.

        Raises:
            RuntimeError: If ``def_fwd`` or ``def_bwd`` has not been called.
        """
        if self.fn_wrapped is None:
            raise RuntimeError(f"`def_fwd` or `def_bwd` not yet called for {self.fn.__name__}")
        array_vjp_arg, nonarray_vjp_arg = partition(vjp_arg, is_array)
        diff_array_vjp_arg, nondiff_array_vjp_arg = partition(array_vjp_arg, is_inexact_array)
        array_args_kwargs, nonarray_args_kwargs = partition((args, kwargs), is_array)
        array_args_kwargs = nondifferentiable(
            array_args_kwargs, name="`*args` and `**kwargs` to `filter_custom_vjp`"
        )
        out = self.fn_wrapped(
            nonarray_vjp_arg,
            nonarray_args_kwargs,
            diff_array_vjp_arg,
            nondiff_array_vjp_arg,
            array_args_kwargs,
        )
        diff_array_out, nondiff_array_out, nonarray_out = out
        return combine(diff_array_out, nondiff_array_out, nonarray_out.value)
