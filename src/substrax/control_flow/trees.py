"""Pytree filtering, combining, node replacement and comparison used by the loop family.

Ported from ``patrick-kidger/equinox`` (``b112222``, Apache-2.0, ``equinox/_filters.py:44-235``,
``equinox/_tree.py:20-364`` and ``equinox/_module/_prebuilt.py:93-112``). ``Static`` is a frozen
dataclass registered with ``jax.tree_util.register_dataclass`` whose two fields are static.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

import jax
import jax.core
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np

from substrax.typing import PyTree


type AxisSpec = bool | Callable[[Any], bool]

_NDARRAY_TYPES: Final = (np.ndarray, np.generic)
_ARRAY_TYPES: Final = (*_NDARRAY_TYPES, jax.Array)
_ARRAY_LIKE_TYPES: Final = (*_ARRAY_TYPES, float, complex, bool, int)


def is_array(element: PyTree) -> bool:
    """Return whether ``element`` is a JAX array or a NumPy array.

    Args:
        element: Any object.

    Returns:
        ``True`` for a ``jax.Array``, a ``numpy.ndarray`` or a NumPy scalar.
    """
    return isinstance(element, _ARRAY_TYPES)


def is_array_like(element: PyTree) -> bool:
    """Return whether ``element`` is an array or a Python ``float``, ``complex``, ``bool``, ``int``.

    Args:
        element: Any object.

    Returns:
        ``True`` for what ``is_array`` accepts, a Python number, or anything with
        ``__jax_array__``.
    """
    return isinstance(element, _ARRAY_LIKE_TYPES) or hasattr(element, "__jax_array__")


def is_inexact_array(element: PyTree) -> bool:
    """Return whether ``element`` is a floating or complex JAX or NumPy array.

    Args:
        element: Any object.

    Returns:
        ``True`` for an array whose dtype is inexact.
    """
    if isinstance(element, _NDARRAY_TYPES):
        return bool(np.issubdtype(element.dtype, np.inexact))
    if isinstance(element, jax.Array):
        return bool(jnp.issubdtype(element.dtype, jnp.inexact))
    return False


def _make_filter_tree(
    is_leaf: Callable[[Any], bool] | None,
) -> Callable[[AxisSpec, Any], PyTree]:
    """A function expanding one filter-spec leaf over its subtree."""

    def _filter_tree(mask: AxisSpec, arg: PyTree) -> PyTree:
        """Expand ``mask`` over ``arg`` into booleans."""
        if isinstance(mask, jax.core.Tracer):
            raise ValueError(  # noqa: TRY004  # the reference's exception type
                "`filter_spec` leaf values cannot be traced arrays."
            )
        if isinstance(mask, bool):
            return jtu.tree_map(lambda _: mask, arg, is_leaf=is_leaf)
        if callable(mask):
            return jtu.tree_map(mask, arg, is_leaf=is_leaf)
        raise ValueError("`filter_spec` must consist of booleans and callables only.")

    return _filter_tree


def filter(
    pytree: PyTree,
    filter_spec: PyTree,
    inverse: bool = False,
    replace: PyTree = None,
    is_leaf: Callable[[Any], bool] | None = None,
) -> PyTree:
    """Replace the leaves of ``pytree`` that fail ``filter_spec`` with ``replace``.

    Args:
        pytree: Any pytree.
        filter_spec: A prefix of ``pytree`` whose leaves are booleans, or callables mapped over
            the matching subtree, saying which leaves to keep.
        inverse: Keep the leaves that fail instead.
        replace: What a dropped leaf becomes.
        is_leaf: As ``jax.tree_util.tree_flatten``.

    Returns:
        A pytree with the structure of ``pytree``.
    """
    inverse = bool(inverse)  # just in case, to make the != trick below work reliably
    filter_tree = jtu.tree_map(_make_filter_tree(is_leaf), filter_spec, pytree)
    return jtu.tree_map(
        lambda mask, x: x if bool(mask) != inverse else replace, filter_tree, pytree
    )


def partition(
    pytree: PyTree,
    filter_spec: PyTree,
    replace: PyTree = None,
    is_leaf: Callable[[Any], bool] | None = None,
) -> tuple[PyTree, PyTree]:
    """Split ``pytree`` into the leaves that pass ``filter_spec`` and the leaves that fail it.

    Equivalent to ``filter(...), filter(..., inverse=True)``; ``combine`` undoes it.

    Args:
        pytree: Any pytree.
        filter_spec: As ``filter``.
        replace: What a leaf becomes in the half it is not in.
        is_leaf: As ``jax.tree_util.tree_flatten``.

    Returns:
        The kept half and the dropped half, each with the structure of ``pytree``.
    """
    filter_tree = jtu.tree_map(_make_filter_tree(is_leaf), filter_spec, pytree)
    left = jtu.tree_map(lambda mask, x: x if mask else replace, filter_tree, pytree)
    right = jtu.tree_map(lambda mask, x: replace if mask else x, filter_tree, pytree)
    return left, right


def _combine(*args: PyTree) -> PyTree:
    """The first argument that is not ``None``."""
    for arg in args:
        if arg is not None:
            return arg
    return None


def _is_none(x: PyTree) -> bool:
    """Whether ``x`` is ``None``."""
    return x is None


def combine(*pytrees: PyTree, is_leaf: Callable[[Any], bool] | None = None) -> PyTree:
    """Combine pytrees of the same structure by taking each leaf's first non-``None`` value.

    Undoes ``filter`` and ``partition``.

    Args:
        *pytrees: Pytrees with one structure.
        is_leaf: As ``partition``.

    Returns:
        A pytree of that structure.
    """

    def _is_leaf(x: PyTree) -> bool:
        """``None`` is a leaf, and so is anything ``is_leaf`` accepts."""
        return _is_none(x) or (is_leaf is not None and is_leaf(x))

    return jtu.tree_map(_combine, *pytrees, is_leaf=_is_leaf)


@jtu.register_dataclass
@dataclass(frozen=True, slots=True, kw_only=True)
class Static:
    """A value held entirely as static metadata, so a transform returns it untouched.

    The value is flattened, so comparing two ``Static`` never calls the value's own ``__eq__``.

    Attributes:
        leaves: The flattened value's leaves.
        treedef: The flattened value's structure.
    """

    leaves: tuple[Any, ...] = field(metadata={"static": True})
    treedef: Any = field(metadata={"static": True})  # jax's treedef class is untyped

    @classmethod
    def from_value(cls, value: PyTree) -> Static:
        """Wrap ``value``.

        Args:
            value: Any pytree.

        Returns:
            The wrapper, whose ``value`` rebuilds ``value``.
        """
        leaves, treedef = jtu.tree_flatten(value)
        return cls(leaves=tuple(leaves), treedef=treedef)

    @property
    def value(self) -> PyTree:
        """The wrapped value."""
        return jtu.tree_unflatten(self.treedef, self.leaves)


#
# tree_at
#


_SENTINEL: PyTree = object()


class _LeafWrapper:
    """A distinct object around a leaf, so it is found by identity."""

    def __init__(self, value: PyTree) -> None:
        self.value = value


def _remove_leaf_wrapper(x: _LeafWrapper) -> PyTree:
    """The wrapped leaf."""
    if not isinstance(x, _LeafWrapper):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError(f"Operation undefined, {x} is not a leaf of the pytree.")
    return x.value


class _CountedIdDict:
    """A dictionary keyed by identity that counts its lookups."""

    def __init__(self, keys: Sequence[Any], values: Sequence[Any]) -> None:
        assert len(keys) == len(values)  # noqa: S101  # the reference's invariant
        self._dict = {id(k): v for k, v in zip(keys, values, strict=False)}
        self._count = {id(k): 0 for k in keys}

    def __contains__(self, item: PyTree) -> bool:
        return id(item) in self._dict

    def __getitem__(self, item: PyTree) -> PyTree:
        self._count[id(item)] += 1
        return self._dict[id(item)]

    def get(self, item: PyTree, default: PyTree) -> PyTree:
        """The value for ``item``, or ``default``."""
        try:
            return self[item]
        except KeyError:
            return default

    def count(self, item: PyTree) -> int:
        """How many times ``item`` was looked up."""
        return self._count[id(item)]


class _DistinctTuple(tuple[Any, ...]):
    """An empty tuple that is a distinct object and a leaf."""

    __slots__ = ()


def _is_empty_tuple(x: PyTree) -> bool:
    """Whether ``x`` is a plain empty tuple."""
    return isinstance(x, tuple) and not hasattr(x, "_fields") and x == ()


def _check_where(
    where: Callable[[PyTree], Any],
    pytree: PyTree,
    node_or_nodes: PyTree,
    is_leaf: Callable[[Any], bool] | None,
) -> None:
    """Refuse a ``where`` that selects by leaf value."""
    # `where` must select by structure alone: the nodes it picks from the unwrapped tree must be
    # the very objects it picks from the wrapped one.
    node_or_nodes_nowrapper = where(pytree)
    leaves1, structure1 = jtu.tree_flatten(node_or_nodes_nowrapper, is_leaf=is_leaf)
    leaves2, structure2 = jtu.tree_flatten(node_or_nodes)
    leaves2 = [_remove_leaf_wrapper(x) for x in leaves2]
    if (
        structure1 != structure2
        or len(leaves1) != len(leaves2)
        or any(l1 is not l2 for l1, l2 in zip(leaves1, leaves2, strict=False))
    ):
        raise ValueError(
            "`where` must use just the PyTree structure of `pytree`. `where` must not "
            "depend on the leaves in `pytree`."
        )


def _replace_fns(
    nodes: Sequence[Any], replace: PyTree, replace_fn: PyTree
) -> list[Callable[..., Any]]:
    """One replacement function per selected node."""
    if replace is _SENTINEL:
        if replace_fn is _SENTINEL:
            raise ValueError("Precisely one of `replace` and `replace_fn` must be specified.")

        def _replace_fn(x: PyTree) -> PyTree:
            """Call ``replace_fn`` on the unwrapped node."""
            x = jtu.tree_map(_remove_leaf_wrapper, x)
            return replace_fn(x)

        return [_replace_fn] * len(nodes)
    if replace_fn is not _SENTINEL:
        raise ValueError("Precisely one of `replace` and `replace_fn` must be specified.")
    if len(nodes) != len(replace):
        raise ValueError(
            "`where` must return a sequence of leaves of the same length as `replace`."
        )
    return [lambda _, r=r: r for r in replace]


def _check_counts(nodes: Sequence[Any], node_replace_fns: _CountedIdDict) -> None:
    """Refuse a ``where`` that selects nothing, or a node twice."""
    for node in nodes:
        count = node_replace_fns.count(node)
        if count == 0:
            raise ValueError("`where` does not specify an element or elements of `pytree`.")
        if count != 1:
            raise ValueError(
                "`where` does not uniquely identify a single element of `pytree`. This "
                "usually occurs when trying to replace a `None` value:\n"
                "\n"
                "  >>> tree_at(lambda t: t[0], (None, None, 1), True)\n"
                "\n"
                "\n"
                "for which the fix is to specify that `None`s should be treated as "
                "leaves:\n"
                "\n"
                "  >>> tree_at(lambda t: t[0], (None, None, 1), True,\n"
                "  ...         is_leaf=lambda x: x is None)"
            )


def tree_at(  # noqa: DOC502  # raised by _check_where, _replace_fns and _check_counts
    where: Callable[[PyTree], Any],
    pytree: PyTree,
    replace: PyTree = _SENTINEL,
    replace_fn: Callable[[Any], Any] = _SENTINEL,
    is_leaf: Callable[[Any], bool] | None = None,
) -> PyTree:
    """Return ``pytree`` with the node or nodes ``where`` selects replaced.

    Nodes are identified by object identity: every leaf is wrapped in a distinct object first,
    so a value repeated in the tree (such as a cached small integer) is still selected once.
    The result is built without calling any node's constructor checks.

    Args:
        where: Takes a pytree of the structure of ``pytree`` and returns the node, or a sequence
            of nodes, to replace. It must select by structure only, never by leaf value.
        pytree: The pytree to modify; it is left unchanged.
        replace: The replacement for a single node, or a sequence of replacements matching the
            nodes ``where`` returns. Exclusive with ``replace_fn``.
        replace_fn: Called on each selected node; its return value replaces it. Exclusive with
            ``replace``.
        is_leaf: As ``jax.tree_util.tree_flatten``; pass ``lambda x: x is None`` to replace
            ``None`` values.

    Returns:
        The modified pytree.

    Raises:
        ValueError: If ``where`` depends on leaf values, selects nothing or a node more than
            once, or if not exactly one of ``replace`` and ``replace_fn`` is given, or their
            lengths disagree.
    """
    # Copying the composite nodes and wrapping every leaf makes every node a distinct Python
    # object, so that `where`'s selection can be matched by `is`.
    pytree = jtu.tree_map(
        lambda x: _DistinctTuple() if _is_empty_tuple(x) else x,
        pytree,
        is_leaf=_is_empty_tuple,
    )
    wrapped = jtu.tree_map(_LeafWrapper, pytree, is_leaf=is_leaf)
    node_or_nodes = where(wrapped)
    _check_where(where, pytree, node_or_nodes, is_leaf)

    # Normalise whether we were passed a single node or a sequence of nodes.
    in_pytree = False

    def _in_pytree(x: PyTree) -> PyTree:
        """Note whether ``where`` returned a node of the tree itself."""
        nonlocal in_pytree
        if x is node_or_nodes:
            in_pytree = True
        return x  # needed for jax.tree_util.Partial, which has a dodgy constructor

    jtu.tree_map(_in_pytree, wrapped, is_leaf=lambda x: x is node_or_nodes)
    if in_pytree:
        nodes = (node_or_nodes,)
        if replace is not _SENTINEL:
            replace = (replace,)
    else:
        nodes = node_or_nodes
    node_replace_fns = _CountedIdDict(nodes, _replace_fns(nodes, replace, replace_fn))

    def _make_replacement(x: PyTree) -> PyTree:
        """The replacement for a selected node, or the unwrapped leaf."""
        return node_replace_fns.get(x, _remove_leaf_wrapper)(x)

    out = jtu.tree_map(_make_replacement, wrapped, is_leaf=lambda x: x in node_replace_fns)
    _check_counts(nodes, node_replace_fns)
    return jtu.tree_map(
        lambda x: () if isinstance(x, _DistinctTuple) else x,
        out,
        is_leaf=lambda x: isinstance(x, _DistinctTuple),
    )


#
# tree_equal
#


def _array_equal(x: PyTree, y: PyTree, npi: PyTree, rtol: PyTree, atol: PyTree) -> PyTree:
    """Whether two arrays of one dtype are equal, or close for inexact ones."""
    assert x.dtype == y.dtype  # noqa: S101  # the reference's invariant
    if (
        isinstance(rtol, (int, float))
        and isinstance(atol, (int, float))
        and rtol == 0
        and atol == 0
    ) or not npi.issubdtype(x.dtype, npi.inexact):
        return npi.all(x == y)
    return npi.allclose(x, y, rtol=rtol, atol=atol)


def _same_shape_and_dtype(x: PyTree, y: PyTree) -> bool:
    """Whether two arrays have one shape and one dtype."""
    return x.shape == y.shape and x.dtype == y.dtype


def _leaf_equal(
    elem: PyTree, elem_: PyTree, *, typematch: bool, rtol: PyTree, atol: PyTree
) -> PyTree:
    """``False`` when the leaves differ statically, else ``True`` or a traced boolean."""
    if typematch and type(elem) is not type(elem_):
        return False
    if isinstance(elem, _NDARRAY_TYPES) and isinstance(elem_, _NDARRAY_TYPES):
        return _same_shape_and_dtype(elem, elem_) and bool(
            _array_equal(elem, elem_, np, rtol, atol)
        )
    if is_array(elem):
        if not (is_array(elem_) and _same_shape_and_dtype(elem, elem_)):
            return False
        return _array_equal(elem, elem_, jnp, rtol, atol)
    if is_array(elem_):
        return False
    differ = elem != elem_
    return not differ


def tree_equal(
    *pytrees: PyTree,
    typematch: bool = False,
    rtol: PyTree = 0.0,
    atol: PyTree = 0.0,
) -> PyTree:
    """Return whether the pytrees have one structure and equal leaves.

    Arrays must have equal shapes and dtypes, and equal values, or values within
    ``allclose(rtol, atol)`` when either tolerance is nonzero. Other leaves compare with
    ``==``. Under ``jit`` the result may be a traced boolean; ``tree_equal(...) is True`` asks
    whether it is statically true.

    Args:
        *pytrees: Pytrees to compare.
        typematch: Also require corresponding leaves to have the same ``type``, so a JAX
            array never equals a NumPy array.
        rtol: The relative tolerance for inexact arrays.
        atol: The absolute tolerance for inexact arrays.

    Returns:
        A boolean, or a boolean tracer.
    """
    flat, treedef = jtu.tree_flatten(pytrees[0])
    traced_out: PyTree = True
    for pytree in pytrees[1:]:
        flat_, treedef_ = jtu.tree_flatten(pytree)
        if treedef_ != treedef:
            return False
        assert len(flat) == len(flat_)  # noqa: S101  # the reference's invariant
        for elem, elem_ in zip(flat, flat_, strict=False):
            equal = _leaf_equal(elem, elem_, typematch=typematch, rtol=rtol, atol=atol)
            if equal is False:
                return False
            if is_array(elem):
                traced_out = traced_out & equal
    return traced_out
