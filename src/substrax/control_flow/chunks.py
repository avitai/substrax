"""Map a function over a leading axis all at once or a chunk at a time, rematerializing chunks."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, overload

import jax
import jax.numpy as jnp

from substrax.math import working_float_dtype
from substrax.typing import PyTree
from substrax.validation import validate_positive_int


def check_batch_size(  # noqa: DOC502  # TypeError/ValueError raised via validate_positive_int
    batch_size: int | None,
) -> int | None:
    """Refuse a ``batch_size`` that is neither ``None`` nor a positive integer.

    Args:
        batch_size: ``None``, or how many elements one chunk maps over.

    Returns:
        ``None``, or the validated plain Python ``int`` chunk size.

    Raises:
        TypeError: If ``batch_size`` is not ``None`` and is a ``bool``, non-integer, or tracer.
        ValueError: If ``batch_size`` is less than ``1``.
    """
    if batch_size is None:
        return None
    return validate_positive_int(batch_size, "batch_size")


def _promote_shared_tree(shared: PyTree) -> tuple[PyTree, list[jnp.dtype | None]]:
    """Promote narrow floating leaves of ``shared`` via ``working_float_dtype``."""
    leaves, treedef = jax.tree.flatten(shared)
    promoted: list[Any] = []
    orig_dtypes: list[jnp.dtype | None] = []
    for leaf in leaves:
        if isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jnp.floating):
            accum_dtype = working_float_dtype(leaf)
            if accum_dtype != leaf.dtype:
                promoted.append(leaf.astype(accum_dtype))
                orig_dtypes.append(leaf.dtype)
                continue
        promoted.append(leaf)
        orig_dtypes.append(None)
    return jax.tree.unflatten(treedef, promoted), orig_dtypes


def _restore_shared_tree(promoted_shared: PyTree, orig_dtypes: list[jnp.dtype | None]) -> PyTree:
    """Cast promoted shared leaves back to their compute dtypes inside a chunk."""
    leaves, treedef = jax.tree.flatten(promoted_shared)
    restored = [
        leaf if orig is None else leaf.astype(orig)
        for leaf, orig in zip(leaves, orig_dtypes, strict=True)
    ]
    return jax.tree.unflatten(treedef, restored)


@overload
def map_in_chunks(
    fn: Callable[[PyTree], PyTree],
    xs: PyTree,
    batch_size: int | None,
) -> PyTree: ...


@overload
def map_in_chunks(
    fn: Callable[[PyTree, PyTree], PyTree],
    xs: PyTree,
    batch_size: int | None,
    *,
    shared: PyTree,
) -> PyTree: ...


def map_in_chunks(
    fn: Callable[..., PyTree],
    xs: PyTree,
    batch_size: int | None,
    *,
    shared: PyTree = None,
) -> PyTree:
    """Apply ``fn`` along the leading axis of ``xs``: one ``jax.vmap``, or chunks of ``batch_size``.

    With a ``batch_size`` the chunks run in ``jax.lax.map``'s loop and ``fn`` is wrapped in
    ``jax.checkpoint``. Under ``vmap`` that is one rematerialized call per chunk, so a reverse
    pass stores each chunk's inputs instead of every chunk's intermediates. ``jax.lax.map``
    handles a last, shorter chunk without padding.

    When loop-invariant operands are passed via ``shared`` (so ``fn`` receives ``(x, shared)``),
    narrow floating array leaves (``bfloat16`` or ``float16``) are promoted with
    :func:`substrax.math.working_float_dtype` outside the chunk loop and cast back inside the
    checkpointed chunk body, while ``float32``/``float64`` and non-floating leaves pass through
    unchanged. Because ``jax.lax.scan``'s transpose accumulates closed-over constant cotangents
    in the constant's own dtype (``jax-ml/jax#27144``), this accumulates shared gradients across
    chunks in ``float32`` (blocked wider-accumulator summation, Blanchard, Higham and Mary 2020,
    doi:10.1137/19M1257780) and rounds back once on exit, without altering forward outputs or
    forward-mode JVP tangents.

    Args:
        fn: Function of ``(x,)`` when ``shared`` is ``None``, or ``(x, shared)`` when given.
        xs: Pytree of arrays sharing a leading axis.
        batch_size: ``None`` for one ``jax.vmap``; otherwise elements per chunk.
        shared: Optional loop-invariant pytree passed as the second argument to ``fn``.

    Returns:
        ``fn``'s outputs stacked along a new leading axis.
    """
    if shared is None:
        if batch_size is None:
            return jax.vmap(fn)(xs)
        return jax.lax.map(jax.checkpoint(fn), xs, batch_size=batch_size)

    if batch_size is None:
        return jax.vmap(lambda item: fn(item, shared))(xs)

    promoted_shared, orig_dtypes = _promote_shared_tree(shared)
    if all(orig is None for orig in orig_dtypes):
        return jax.lax.map(jax.checkpoint(lambda item: fn(item, shared)), xs, batch_size=batch_size)

    def _chunk_body(item: PyTree) -> PyTree:
        return fn(item, _restore_shared_tree(promoted_shared, orig_dtypes))

    return jax.lax.map(jax.checkpoint(_chunk_body), xs, batch_size=batch_size)
