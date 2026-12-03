"""Map a function over a leading axis all at once or a chunk at a time, rematerializing chunks."""

from __future__ import annotations

from collections.abc import Callable

import jax

from substrax.typing import PyTree


def check_batch_size(batch_size: int | None) -> None:
    """Refuse a ``batch_size`` that is neither ``None`` nor a positive integer.

    Args:
        batch_size: ``None``, or how many elements one chunk maps over.

    Raises:
        ValueError: If ``batch_size`` is not ``None`` and not a positive ``int``.
    """
    if batch_size is None:
        return
    if type(batch_size) is not int or batch_size < 1:
        msg = f"batch_size must be None or a positive int, got {batch_size!r}"
        raise ValueError(msg)


def map_in_chunks(fn: Callable[[PyTree], PyTree], xs: PyTree, batch_size: int | None) -> PyTree:
    """Apply ``fn`` along the leading axis of ``xs``: one ``jax.vmap``, or chunks of ``batch_size``.

    With a ``batch_size`` the chunks run in ``jax.lax.map``'s loop and ``fn`` is wrapped in
    ``jax.checkpoint``. Under ``vmap`` that is one rematerialized call per chunk, so a reverse
    pass stores each chunk's inputs instead of every chunk's intermediates. The checkpoint per
    chunk follows DiffBio's ``map_in_chunks`` (``src/diffbio/core/soft_ops/_utils.py:204``);
    ``jax.lax.map`` handles a last, shorter chunk without padding.

    Args:
        fn: Function of one element of ``xs``.
        xs: Pytree of arrays sharing a leading axis.
        batch_size: ``None`` for one ``jax.vmap``; otherwise elements per chunk.

    Returns:
        ``fn``'s outputs stacked along a new leading axis.
    """
    if batch_size is None:
        return jax.vmap(fn)(xs)
    return jax.lax.map(jax.checkpoint(fn), xs, batch_size=batch_size)
