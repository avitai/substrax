"""Map a function over a leading axis all at once or a chunk at a time, rematerializing chunks."""

from __future__ import annotations

from collections.abc import Callable
from typing import overload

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


def _promote_narrow_float(leaf: PyTree) -> PyTree:
    """Promote narrow floating JAX arrays via ``working_float_dtype``; pass others through."""
    if isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jnp.floating):
        return leaf.astype(working_float_dtype(leaf))
    return leaf


def _restore_leaf_dtype(promoted: PyTree, original: PyTree) -> PyTree:
    """Cast a promoted floating leaf back to its original compute dtype."""
    if (
        isinstance(promoted, jax.Array)
        and isinstance(original, jax.Array)
        and jnp.issubdtype(original.dtype, jnp.floating)
    ):
        return promoted.astype(original.dtype)
    return promoted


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
            Because ``shared=None`` means "not given", passing ``shared=None`` with a
            two-argument ``fn`` raises ``TypeError``. Callers whose shared operand is optional
            should pack it in a container such as ``shared=(operand,)``, where ``None`` inside
            the tuple is passed through unchanged.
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

    promoted_shared = jax.tree.map(_promote_narrow_float, shared)

    def _chunk_body(item: PyTree) -> PyTree:
        return fn(item, jax.tree.map(_restore_leaf_dtype, promoted_shared, shared))

    return jax.lax.map(jax.checkpoint(_chunk_body), xs, batch_size=batch_size)
