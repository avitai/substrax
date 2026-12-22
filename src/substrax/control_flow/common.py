"""The rewrite shared by every kind of loop: buffers, per-lane selects and ``max_steps``.

``common_rewrite`` turns ``cond_fun``, ``body_fun`` and ``init_val`` into a loop whose predicate
is ``unvmap_any(cond_fun(val)) & (step < max_steps)``, so the loop is unbatched under ``vmap``;
each batch element whose own predicate is false is held in place by a select. Buffers are
arrays the body only reads (``buf[i]``) and writes once per location
(``buf.at[i].set(x, pred=...)``); their select is moved inside the write, so the write happens in
place.

Ported from ``patrick-kidger/equinox`` (``b112222``, Apache-2.0,
``equinox/internal/_loop/common.py:1-552``).
"""

from __future__ import annotations

import itertools as it
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.extend.core
import jax.numpy as jnp
import jax.tree_util as jtu
from jax import lax
from jax.interpreters import ad, batching, mlir

from substrax.control_flow.nontraceable import nonbatchable
from substrax.control_flow.primitive import create_vprim
from substrax.control_flow.trees import combine, is_array, partition, tree_at, tree_equal
from substrax.control_flow.unvmap import unvmap_any
from substrax.typing import PyTree


def _select_if_vmap_impl(pred: PyTree, x: PyTree, y: PyTree) -> PyTree:
    """Return ``x``: an unbatched predicate is always true."""
    # Not including the following, as it destroys performance on the GPU: it seems like
    # a copy of `x` is being made.
    #
    # x = error_if(x, jnp.invert(pred), msg)
    del pred, y
    return x


def _select_if_vmap_abstract(pred: PyTree, x: PyTree, y: PyTree) -> PyTree:
    """The output has ``x``'s shape and dtype."""
    del pred, y
    return x


def _select_if_vmap_jvp(primals: PyTree, tangents: PyTree) -> tuple[Any, Any]:
    """Select the tangents as the primals."""
    pred, x, y = primals
    _, tx, ty = tangents
    assert x.shape == tx.aval.shape  # noqa: S101  # the reference's invariant
    assert x.dtype == tx.aval.dtype  # noqa: S101  # the reference's invariant
    assert y.shape == ty.aval.shape  # noqa: S101  # the reference's invariant
    assert y.dtype == ty.aval.dtype  # noqa: S101  # the reference's invariant
    out = _select_if_vmap(pred, x, y, makes_false_steps=False)
    if type(tx) is ad.Zero and type(ty) is ad.Zero:
        t_out = tx
    else:
        if type(tx) is ad.Zero:
            tx = jnp.zeros(tx.aval.shape, tx.aval.dtype)  # pyright: ignore[reportAttributeAccessIssue]
        if type(ty) is ad.Zero:
            ty = jnp.zeros(ty.aval.shape, ty.aval.dtype)  # pyright: ignore[reportAttributeAccessIssue]
        t_out = _select_if_vmap(pred, tx, ty, makes_false_steps=False)
    return out, t_out


def _select_if_vmap_transpose(ct: PyTree, pred: PyTree, x: PyTree, y: PyTree) -> list[Any]:
    """Route the cotangent to ``x`` or ``y`` by the predicate."""
    assert not ad.is_undefined_primal(pred)  # noqa: S101  # the reference's invariant
    assert ct.shape == x.aval.shape  # noqa: S101  # the reference's invariant
    assert ct.dtype == x.aval.dtype  # noqa: S101  # the reference's invariant
    assert ct.shape == y.aval.shape  # noqa: S101  # the reference's invariant
    assert ct.dtype == y.aval.dtype  # noqa: S101  # the reference's invariant
    if type(ct) is ad.Zero:
        ct_x = None
        ct_y = None
    else:
        zero = jnp.zeros(ct.shape, ct.dtype)
        if ad.is_undefined_primal(x):
            ct_x = _select_if_vmap(pred, ct, zero, makes_false_steps=False)
        else:
            ct_x = None
        if ad.is_undefined_primal(y):
            ct_y = _select_if_vmap(pred, zero, ct, makes_false_steps=False)
        else:
            ct_y = None
    return [None, ct_x, ct_y]


def _select_if_vmap_batch(
    axis_size: int, axis_name: PyTree, trace: PyTree, inputs: PyTree, batch_axes: PyTree
) -> tuple[Any, Any]:
    """Broadcast to the batch, selecting per lane when ``pred`` is batched."""
    del axis_name, trace
    pred, x, y = inputs
    bp, bx, by = batch_axes
    if bp is None:
        if bx is None:
            if by is None:
                out_axis = None
            else:
                x = jnp.broadcast_to(x, (axis_size, *x.shape))
                y = jnp.moveaxis(y, by, 0)
                out_axis = 0
        elif by is None:
            x = jnp.moveaxis(x, bx, 0)
            y = jnp.broadcast_to(y, (axis_size, *y.shape))
            out_axis = 0
        else:
            x = jnp.moveaxis(x, bx, 0)
            y = jnp.moveaxis(y, by, 0)
            out_axis = 0
        out = _select_if_vmap(pred, x, y, makes_false_steps=False)
    else:
        out = jax.vmap(lax.select, in_axes=(bp, bx, by))(pred, x, y)
        out_axis = 0
    return out, out_axis


select_if_vmap_p = jax.extend.core.Primitive("select_if_vmap")
select_if_vmap_p.def_impl(_select_if_vmap_impl)
select_if_vmap_p.def_abstract_eval(_select_if_vmap_abstract)
ad.primitive_jvps[select_if_vmap_p] = _select_if_vmap_jvp
ad.primitive_transposes[select_if_vmap_p] = _select_if_vmap_transpose
batching.axis_primitive_batchers[select_if_vmap_p] = _select_if_vmap_batch
mlir.register_lowering(
    select_if_vmap_p, mlir.lower_fun(_select_if_vmap_impl, multiple_results=False)
)


# We want to insert `lax.select`s to avoid updating any batch elements in the loop that
# have a False predicate. (But the loop is still going whilst other batch elements have
# a True predicate). However, if we have no vmap at all, then we can be slightly more
# efficient: don't introduce a select at all.
def _select_if_vmap(pred: PyTree, x: PyTree, y: PyTree, makes_false_steps: bool) -> PyTree:
    """As `lax.select(pred, x, y)` if `pred` is vmap'd.

    Not-vmap'd `pred` are assumed to be `True`, so that in this case `x` is returned
    unconditionally.
    """
    if makes_false_steps:
        return lax.select(pred, x, y)
    pred = fixed_asarray(pred)
    assert pred.shape == ()  # noqa: S101  # the reference's invariant
    assert pred.dtype == jnp.bool_  # noqa: S101  # the reference's invariant
    x = fixed_asarray(x)
    y = fixed_asarray(y)
    assert x.shape == y.shape  # noqa: S101  # the reference's invariant
    assert x.dtype == y.dtype  # noqa: S101  # the reference's invariant
    return select_if_vmap_p.bind(pred, x, y)


def _maybe_set_impl(
    pred: PyTree,
    xs: PyTree,
    x: PyTree,
    *i_dynamic_leaves: PyTree,
    i_static: PyTree,
    i_treedef: PyTree,
    kwargs: PyTree,
    makes_false_steps: bool,
) -> list[Any]:
    """Write ``x`` at ``i``, or the value already there where ``pred`` fails."""
    i_static = _to_raw_slice(i_static)
    i = combine(i_static, jtu.tree_unflatten(i_treedef, i_dynamic_leaves))
    kwargs_dict = dict(kwargs)
    x = _select_if_vmap(pred, x, xs.at[i].get(**kwargs_dict), makes_false_steps)
    return [xs.at[i].set(x, **kwargs_dict)]


def _maybe_set_abstract(
    pred: PyTree,
    xs: PyTree,
    x: PyTree,
    *i_dynamic_leaves: PyTree,
    i_static: PyTree,
    i_treedef: PyTree,
    kwargs: PyTree,
    makes_false_steps: bool,
) -> list[Any]:
    """The output has ``xs``'s shape and dtype."""
    del pred, x, i_dynamic_leaves, i_static, i_treedef, kwargs, makes_false_steps
    return [xs]


def _maybe_set_jvp(
    primals: PyTree,
    tangents: PyTree,
    *,
    i_static: PyTree,
    i_treedef: PyTree,
    kwargs: PyTree,
    makes_false_steps: bool,
) -> tuple[list[Any], list[Any]]:
    """Write the tangent of ``x`` into the tangent of ``xs``."""
    pred, xs, x, *i_dynamic_leaves = primals
    _, t_xs, t_x, *_ = tangents
    i_static = _to_raw_slice(i_static)
    i = combine(i_static, jtu.tree_unflatten(i_treedef, i_dynamic_leaves))
    out = _maybe_set(pred, xs, x, i, kwargs=dict(kwargs), makes_false_steps=makes_false_steps)
    if type(t_x) is ad.Zero and type(t_xs) is ad.Zero:
        t_out = t_xs
    else:
        if type(t_x) is ad.Zero:
            t_x = jnp.zeros(t_x.aval.shape, t_x.aval.dtype)  # pyright: ignore[reportAttributeAccessIssue]
        if type(t_xs) is ad.Zero:
            t_xs = jnp.zeros(t_xs.aval.shape, t_xs.aval.dtype)  # pyright: ignore[reportAttributeAccessIssue]
        t_out = _maybe_set(
            pred, t_xs, t_x, i, kwargs=dict(kwargs), makes_false_steps=makes_false_steps
        )
    return [out], [t_out]


def _maybe_set_transpose(
    ct_out: PyTree,
    pred: PyTree,
    xs: PyTree,
    x: PyTree,
    *i_dynamic_leaves: PyTree,
    i_static: PyTree,
    i_treedef: PyTree,
    kwargs: PyTree,
    makes_false_steps: bool,
) -> list[Any]:
    """Pass the buffer's cotangent through and read ``x``'s at ``i``."""
    assert not ad.is_undefined_primal(pred)  # noqa: S101  # the reference's invariant
    for z in i_dynamic_leaves:
        assert not ad.is_undefined_primal(z)  # noqa: S101  # the reference's invariant
    i_static = _to_raw_slice(i_static)
    i = combine(i_static, jtu.tree_unflatten(i_treedef, i_dynamic_leaves))
    [ct_out] = ct_out
    # For an undefined `xs`: not updating a zero! `_Buffer`s are write-once to each location,
    # so when transposed they are read-once from each location, meaning if we read from `i`
    # now then we will never do so again, so we can skip placing a zero there.
    #
    # Besides just being a nice efficiency gain: this is actually important for
    # working around b/288798733, in which having extra dynamic_update_slices causes
    # operations to happen out-of-place.
    ct_xs = ct_out if ad.is_undefined_primal(xs) else None
    if ad.is_undefined_primal(x):
        if type(ct_out) is ad.Zero:
            ct_x = None
        else:
            ct_x = ct_out.at[i].get(**dict(kwargs))
            ct_x = _select_if_vmap(pred, ct_x, jnp.zeros_like(ct_x), makes_false_steps)
    else:
        ct_x = None
    return [None, ct_xs, ct_x] + [None] * len(i_dynamic_leaves)


maybe_set_p = create_vprim(
    "maybe_set",
    _maybe_set_impl,
    _maybe_set_abstract,
    _maybe_set_jvp,
    _maybe_set_transpose,
)


@jtu.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class _HashableSlice:
    """A ``slice`` that can be a primitive parameter."""

    start: PyTree
    stop: PyTree
    step: PyTree


def _is_hashable_slice(x: PyTree) -> bool:
    """Whether ``x`` is a ``_HashableSlice``."""
    return isinstance(x, _HashableSlice)


def _to_hashable_slice_impl(x: PyTree) -> PyTree:
    """A ``_HashableSlice`` for a ``slice``; anything else as it is."""
    if isinstance(x, slice):
        return _HashableSlice(start=x.start, stop=x.stop, step=x.step)
    return x


def _to_raw_slice_impl(x: PyTree) -> PyTree:
    """A ``slice`` for a ``_HashableSlice``; anything else as it is."""
    if _is_hashable_slice(x):
        return slice(x.start, x.stop, x.step)
    return x


def _to_hashable_slice(tree: PyTree) -> PyTree:
    """Replace the slices in an index."""
    return jtu.tree_map(_to_hashable_slice_impl, tree)


def _to_raw_slice(tree: PyTree) -> PyTree:
    """Restore the slices in an index."""
    return jtu.tree_map(_to_raw_slice_impl, tree, is_leaf=_is_hashable_slice)


# This is a carefully optimised routine, that relies on the special behaviour exhibited
# by `_Buffer`.
# The main one is fact that `_Buffer`s are write-once to each location, so they
# are read-once to each location when transposed. This means we can skip placing zeros
# in the cotangent of `xs`. This reduces the number of in-place updates on the backward
# pass from 2 to 0. This ends up being really important for efficiency, due to
# b/288798733.
# Second, the fact that unbatched `pred` are necessarily always True (due to being
# used inside a while loop) means that we use `_select_if_vmap` over simply
# `lax.select`.
def _maybe_set(
    pred: PyTree,
    xs: PyTree,
    x: PyTree,
    i: PyTree,
    *,
    kwargs: dict[str, Any],
    makes_false_steps: bool,
) -> PyTree:
    """As `lax.select(pred, xs.at[i].set(x, **kwargs), xs)`, writing each location at most once.

    That every location `i` is written to at most once gives a more efficient transpose rule.
    Also assumes that non-vmap'd `pred` is always `True`.
    """
    if jnp.shape(pred) != () or jnp.result_type(pred) != jnp.bool_:
        raise ValueError("predicate must be a boolean scalar.")
    with jax.numpy_dtype_promotion("standard"):
        dtype = jnp.result_type(x, xs)
        xs_dtype = jnp.result_type(xs)
    if dtype != xs_dtype:
        raise ValueError(
            "When doing `buffer.at[i].set(value)`, then `value` must have a dtype that "
            "can be promoted to the same dtype as `buffer`."
        )
    x = fixed_asarray(x).astype(dtype)
    x = jnp.broadcast_to(x, jax.eval_shape(lambda: xs[i]).shape)
    i_dynamic, i_static = partition(i, is_array)
    i_static = _to_hashable_slice(i_static)
    i_dynamic_leaves, i_treedef = jtu.tree_flatten(i_dynamic)
    [out] = maybe_set_p.bind(
        pred,
        xs,
        x,
        *i_dynamic_leaves,
        i_static=i_static,
        i_treedef=i_treedef,
        kwargs=tuple(kwargs.items()),
        makes_false_steps=makes_false_steps,
    )
    return out


class _MetaBufferItem(type):
    """The metaclass whose ``isinstance`` unwraps buffers."""

    annotation: PyTree

    def __instancecheck__(cls, instance: PyTree) -> bool:
        annotation = cls.annotation
        while type(instance) is _Buffer:
            instance = instance.array
        return isinstance(instance, annotation)


class MaybeBuffer:
    """An annotation, ``MaybeBuffer[T]``, for a value that is ``T`` or a loop buffer wrapping one.

    ``isinstance(value, MaybeBuffer[T])`` unwraps any buffers around ``value`` and then checks
    ``T``, so a runtime type checker accepts a body function's buffer arguments.
    """

    def __class_getitem__(cls, item: PyTree) -> type:
        """Return a class whose ``isinstance`` check unwraps buffers before checking ``item``."""

        class _BufferItem(metaclass=_MetaBufferItem):
            annotation = item

        return _BufferItem


@jtu.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class _Buffer:
    """An array the loop body writes once per location, in place."""

    array: Any  # an array, or a _Buffer
    pred: Any  # a boolean scalar
    tag: object = field(metadata={"static": True})
    makes_false_steps: bool = field(metadata={"static": True})

    def __getitem__(self, item: PyTree) -> PyTree:
        return self.array[item]

    def apply(
        self,
        pred: PyTree,
        item: PyTree,
        x: PyTree,
        op: Callable[..., Any],
        kwargs: dict[str, Any],
        makes_false_steps: bool,
    ) -> _Buffer:
        """Apply a write to the innermost array, with this buffer's predicate."""
        pred = pred & self.pred
        if isinstance(self.array, _Buffer):
            array = self.array.apply(pred, item, x, op, kwargs, makes_false_steps)
        else:
            array = op(
                pred,
                self.array,
                x,
                item,
                kwargs=kwargs,
                makes_false_steps=makes_false_steps,
            )
        return _Buffer(
            array=array, pred=self.pred, tag=self.tag, makes_false_steps=self.makes_false_steps
        )

    @property
    def at(self) -> _BufferAt:
        """The ``.at`` indexer."""
        return _BufferAt(buffer=self, makes_false_steps=self.makes_false_steps)

    @property
    def shape(self) -> PyTree:
        """The array's shape."""
        return self.array.shape

    @property
    def dtype(self) -> PyTree:
        """The array's dtype."""
        return self.array.dtype

    @property
    def size(self) -> PyTree:
        """The array's size."""
        return self.array.size


@jtu.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class _BufferAt:
    """The ``.at`` indexer of a buffer."""

    buffer: _Buffer
    makes_false_steps: bool = field(metadata={"static": True})

    def __getitem__(self, item: PyTree) -> _BufferItem:
        return _BufferItem(buffer=self.buffer, item=item, makes_false_steps=self.makes_false_steps)


@jtu.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class _BufferItem:
    """A buffer location, written with ``set``."""

    buffer: _Buffer
    item: PyTree
    makes_false_steps: bool = field(metadata={"static": True})

    def set(self, x: PyTree, *, pred: PyTree = True, **kwargs: PyTree) -> _Buffer:
        """Write ``x`` here where ``pred`` holds."""
        makes_false_steps = self.makes_false_steps if pred is True else True
        return self.buffer.apply(pred, self.item, x, _maybe_set, kwargs, makes_false_steps)


def buffer_at_set(
    buffer: PyTree, item: PyTree, x: PyTree, *, pred: PyTree = True, **kwargs: PyTree
) -> PyTree:
    """As ``buffer.at[item].set(x)``, with a ``pred`` that may be an array, buffer or not.

    Useful when calling a buffer-using ``cond_fun`` or ``body_fun`` outside a loop, where
    ``buffer`` is a plain array.

    Args:
        buffer: A loop buffer or an array.
        item: The location written.
        x: The value written.
        pred: Write only where this boolean scalar is true.
        **kwargs: Passed on to ``.at[item].set``.

    Returns:
        The updated buffer or array.
    """
    if isinstance(buffer, _Buffer):
        return buffer.at[item].set(x, pred=pred, **kwargs)
    if pred is not True:
        x = jnp.where(pred, x, buffer.at[item].get(**kwargs))
    return buffer.at[item].set(x)


def _is_buffer(x: PyTree) -> bool:
    """Whether ``x`` is a ``_Buffer``."""
    return isinstance(x, _Buffer)


def _unwrap_buffers(x: PyTree) -> PyTree:
    """The array inside any nesting of buffers."""
    while _is_buffer(x):
        x = x.array
    return x


# Work around JAX issue #15676.
# This issue arises with both JVP tracing and make_jaxpr tracing. The former can be
# handled with a custom_jvp, but the latter cannot. So we need to just call `jnp.array`
# instead.
fixed_asarray = jnp.array


def _structure_diff(struct: PyTree, struct2: PyTree) -> str:
    """A line diff of two structures' representations."""
    string = repr(struct)
    string2 = repr(struct2)
    out: list[str] = []
    for line, line2 in it.zip_longest(string.split("\n"), string2.split("\n"), fillvalue=""):
        if line == line2:
            out.append("  " + line)
        else:
            out.append("- " + line)
            out.append("+ " + line2)
    return "\n".join(out)


def common_rewrite(  # noqa: C901, PLR0915  # ported whole: nested rules, as in the reference
    cond_fun: Callable[[Any], Any],
    body_fun: Callable[[Any], Any],
    init_val: PyTree,
    max_steps: int | None,
    buffers: Callable[[Any], Any] | None,
    makes_false_steps: bool,
) -> tuple[Callable[[Any], Any], Callable[[Any], Any], PyTree, Callable[..., Any]]:
    """Rewrite a loop for efficient in-place updates, efficient and correct ``vmap``, and a bound.

    The efficient in-place updates are done using buffers. These mean that we get to
    interchange `select` (from vmap) and `scatter` (from the in-place update) so that
    they happen in the efficient order. Specifically for `checkpointed_while_loop`, it
    also means we don't need to save our buffers in the list of checkpoints.

    The efficient vmap is done by always having an unvmap'd return value from
    `cond_fun`: essentially we reduce from the vmap'd case to the no-vmap case here.
    This ensures that (a) `bounded_while_loop` exhibits early-exit, as our `lax.cond`s
    don't get turned into `lax.select`s, and (b) `checkpointed_while_loop` has the
    correct logic on the backward pass. (As all checkpoints need to be in lockstep
    across the batch.)

    Args:
        cond_fun: As ``lax.while_loop``.
        body_fun: As ``lax.while_loop``.
        init_val: As ``lax.while_loop``.
        max_steps: Stop unconditionally after this many steps; ``None`` for no bound.
        buffers: Selects the buffers from a value, or ``None``.
        makes_false_steps: Whether the loop runs steps whose predicate is false, which then
            write nothing.

    Returns:
        The rewritten ``cond_fun``, ``body_fun`` and initial value, whose carry is
        ``(step, pred, prev_pred, val)``, and a function of ``is_leaf`` selecting the buffers'
        leaves from such a carry.
    """
    if buffers is None:

        def new_buffers(is_leaf: PyTree) -> Callable[[Any], list[Any]]:
            """A selector of the carry's buffer leaves."""
            del is_leaf
            return lambda val: []  # noqa: ARG005  # selects no buffers

    else:

        def new_buffers(is_leaf: PyTree) -> Callable[[Any], list[Any]]:
            """A selector of the carry's buffer leaves."""

            def new_buffers2(val: PyTree) -> list[Any]:
                """The buffer leaves of a rewritten carry."""
                _, _, _, val = val  # ignore step and pred
                bufs = buffers(val)
                # Ignore the ._pred attribute of nested buffers.
                # This is kind of a hack: we're special-casing support for nested
                # buffers so that end users don't have to do the ._array lookup
                # themselves.
                tree = jtu.tree_map(_unwrap_buffers, bufs, is_leaf=_is_buffer)
                return jtu.tree_leaves(tree, is_leaf=is_leaf)

            return new_buffers2

    def _wrap_buffers(val: PyTree, pred: PyTree, tag: object) -> PyTree:
        """Wrap the selected leaves of ``val`` as buffers."""

        def wrap_buffer(leaf: PyTree) -> _Buffer:
            """Wrap one array as a buffer."""
            if not is_array(leaf):
                raise ValueError("Only arrays can be treated as buffers.")
            return _Buffer(array=leaf, pred=pred, tag=tag, makes_false_steps=makes_false_steps)

        _, _, _, buffer_val = tree_at(
            new_buffers(None), (None, None, None, val), replace_fn=wrap_buffer
        )
        return buffer_val

    def new_cond_fun(val: PyTree) -> PyTree:
        """Continue while any lane's predicate holds, up to the bound."""
        step, pred, prev_pred, val = val
        del pred
        # Note that this is actually recomputing `pred`!
        # For some reason this is actually a minor performance optimisation.
        # See https://github.com/patrick-kidger/diffrax/issues/274
        buffer_val = _wrap_buffers(val, prev_pred, None)
        out = unvmap_any(cond_fun(buffer_val))
        if max_steps is not None:
            if type(max_steps) is not int:
                raise ValueError("`max_steps` must be a Python integer")
            out = out & (step < max_steps)
        # Need to allow being constant across the batch. This seems to arise in some
        # edge case when using `bounded_while_loop`, in which:
        # - `lax.scan` saves a copy of its state (in particular `step`) for use in the
        #    backward pass;
        # - for some reason the `jax.checkpoint` causes such state to pick up a spurious
        #   batch tracer.
        # See:
        # https://github.com/patrick-kidger/optimistix/issues/48#issuecomment-2009221739
        return nonbatchable(
            out,
            name="`substrax.control_flow.while_loop`",
            allow_constant_across_batch=True,
        )

    def new_body_fun(val: PyTree) -> PyTree:
        """Take one step, holding finished lanes in place."""
        tag = object()

        def is_our_buffer(node: PyTree) -> bool:
            """Whether ``node`` is a buffer of this step."""
            return isinstance(node, _Buffer) and node.tag is tag

        def unwrap_and_select(leaf: PyTree, leaf2: PyTree) -> PyTree:
            """Unwrap a buffer, or select a value."""
            if is_our_buffer(leaf):
                assert is_our_buffer(leaf2)  # noqa: S101  # the reference's invariant
                # sanity check that this is the lowest buffer, i.e. when nesting
                # multiple checkpointed_while_loops.
                assert is_array(leaf.array)  # noqa: S101  # the reference's invariant
                assert is_array(leaf2.array)  # noqa: S101  # the reference's invariant
                return leaf2.array
            return _select_if_vmap(pred, leaf2, leaf, makes_false_steps)

        step, pred, _, val = val
        buffer_val = _wrap_buffers(val, pred, tag)
        buffer_val2 = body_fun(buffer_val)
        # Needed to work with `disable_jit`, as then we lose the automatic
        # ArrayLike->Array cast provided by JAX's while loops.
        # The input `val` is already cast to Array below, so this matches that.
        buffer_val2 = jtu.tree_map(fixed_asarray, buffer_val2)
        # Strip `.named_shape`; c.f. Diffrax issue #246
        struct = jax.eval_shape(lambda: buffer_val)
        struct2 = jax.eval_shape(lambda: buffer_val2)
        struct = jtu.tree_map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), struct)
        struct2 = jtu.tree_map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), struct2)
        if not tree_equal(struct, struct2):
            raise ValueError(
                "`body_fun` must have the same input and output structure. Difference "
                "is:\n" + _structure_diff(struct, struct2)
            )
        val2 = jtu.tree_map(unwrap_and_select, buffer_val, buffer_val2, is_leaf=is_our_buffer)
        step2 = step + 1
        pred2 = pred & cond_fun(buffer_val2)
        return step2, pred2, pred, val2

    init_val = jtu.tree_map(fixed_asarray, init_val)
    init_buffer_val = _wrap_buffers(init_val, jnp.array(True), None)
    init_pred = jnp.array(cond_fun(init_buffer_val))
    new_init_val = (jnp.array(0), init_pred, jnp.array(True), init_val)

    return new_cond_fun, new_body_fun, new_init_val, new_buffers
