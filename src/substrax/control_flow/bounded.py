"""A while loop differentiable in both modes, bounded by ``max_steps``: ``bounded_while_loop``.

The loop is a tree of nested ``lax.scan``s of ``base`` steps each, every step a ``lax.cond``
on the predicate, with ``jax.checkpoint`` above the lowest level. Time and memory grow with
``max_steps``, but the loop exits early once the predicate is false.

Ported from ``patrick-kidger/equinox`` (``b112222``, Apache-2.0,
``equinox/internal/_loop/bounded.py:1-78``).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import jax
import jax.tree_util as jtu
from jax import lax

from substrax.control_flow.common import common_rewrite, fixed_asarray
from substrax.typing import PyTree
from substrax.validation import validate_non_negative_int, validate_positive_int


_MIN_BOUNDED_BASE = 2


def bounded_while_loop[T](  # noqa: DOC503  # TypeError raised via substrax.validation
    cond_fun: Callable[[T], Any],
    body_fun: Callable[[T], T],
    init_val: T,
    *,
    max_steps: int,
    buffers: Callable[[T], Any] | None = None,
    base: int = 16,
) -> T:
    """Run a reverse-mode autodifferentiable while loop of at most ``max_steps`` steps.

    Args:
        cond_fun: As ``lax.while_loop``.
        body_fun: As ``lax.while_loop``.
        init_val: As ``lax.while_loop``.
        max_steps: A bound on the number of steps, after which the loop stops
            unconditionally.
        buffers: Selects the buffers of a value: every leaf of
            ``tree_leaves(buffers(init_val))`` must be an array, and becomes a buffer
            supporting only ``[]`` and ``.at[].set()``, written without copies.
        base: Run time increases slightly as ``base`` increases; compilation time decreases
            substantially as ``math.ceil(math.log(max_steps, base))`` decreases.

    Returns:
        The final value, as ``lax.while_loop``.

    Raises:
        TypeError: If ``max_steps`` or ``base`` is a ``bool``, non-integer, or tracer.
        ValueError: If ``max_steps`` is negative or ``base`` is below two.
    """
    max_steps = validate_non_negative_int(max_steps, "max_steps")
    base = validate_positive_int(base, "base")
    if base < _MIN_BOUNDED_BASE:
        raise ValueError(f"base must be at least {_MIN_BOUNDED_BASE}, got {base}")
    init_val = jtu.tree_map(fixed_asarray, init_val)
    if max_steps == 0:
        return init_val

    cond_fun_, body_fun_, init_val_, _ = common_rewrite(
        cond_fun, body_fun, init_val, max_steps, buffers, makes_false_steps=True
    )
    del cond_fun, body_fun, init_val
    rounded_max_steps = base ** math.ceil(math.log(max_steps, base))
    _, _, _, val = _while_loop(cond_fun_, body_fun_, init_val_, rounded_max_steps, base)
    return val


def _while_loop(
    cond_fun: Callable[[Any], Any],
    body_fun: Callable[[Any], Any],
    val: PyTree,
    max_steps: int,
    base: int,
) -> PyTree:
    """Run ``max_steps`` steps as ``base`` nested scans of conditional steps."""
    if max_steps == 1:
        return body_fun(val)

    def call(val: PyTree) -> PyTree:
        """Run the next level down."""
        return _while_loop(cond_fun, body_fun, val, max_steps // base, base)

    def scan_fn(val: PyTree, _: PyTree) -> tuple[Any, None]:
        """Run one level-down block if the predicate holds."""
        return lax.cond(cond_fun(val), call, lambda x: x, val), None

    # Don't put checkpointing on the lowest level
    if max_steps != base:
        scan_fn = jax.checkpoint(scan_fn, prevent_cse=False)

    return lax.scan(scan_fn, val, xs=None, length=base)[0]
