"""Errors raised from traced values at run time: ``error_if`` and ``branched_error_if``.

The check is a ``lax.cond`` on the predicate whose true branch calls a ``jax.pure_callback``
that raises, so it holds under ``jit`` and ``vmap``. A check whose predicate is known to be
false at trace time is left out of the program.

Ported from ``patrick-kidger/equinox`` (``b112222``, Apache-2.0, ``equinox/_errors.py:29-359``):
the reference's default ``raise`` behaviour.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import jax
import jax.core
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
from jax import lax

from substrax.control_flow.ad import filter_custom_jvp
from substrax.control_flow.trees import combine, is_array, partition
from substrax.control_flow.unvmap import unvmap_any
from substrax.typing import PyTree


def _nan_like(x: PyTree) -> PyTree:
    """A dummy of ``x``'s shape: NaN, the integer maximum, or ``True``."""
    dtype = np.result_type(x)
    if np.issubdtype(dtype, np.inexact):
        return np.broadcast_to(np.array(np.nan, dtype), x.shape)
    if np.issubdtype(dtype, np.integer):
        return np.broadcast_to(np.array(np.iinfo(dtype).max, dtype), x.shape)
    if np.issubdtype(dtype, np.bool_):
        return np.broadcast_to(np.array(True, dtype), x.shape)
    return x


_TPU_MSG = """

Computation halted with the above error message. No Python exception is being raised as
it looks like you're on the TPU, and the TPU runtime doesn't support raising errors.

If you are running this program interactively (e.g. in a Colab notebook), then you may
now press enter to attempt to finish running the program, using dummy values (e.g. NaN).

Otherwise, to avoid downstream errors the program will now stay in an infinite loop.
You will need to manually kill this job and/or restart the runtime.
"""


class _RunTimeCheckError(RuntimeError):
    """The error a failed run-time check raises inside its callback."""


def _get_message(pred: PyTree, message_index: PyTree, msgs: Sequence[str]) -> str:
    """The message to raise, for each batch element that failed."""
    pred = np.asarray(pred)
    message_index = np.asarray(message_index)
    if pred.shape != message_index.shape:  # due to vmap_method="broadcast_all"
        # Don't use an `assert`, we need to be able to report our errors out to JAX.
        return "Internal error in substrax.control_flow."
    if np.any(message_index < 0):
        return (
            "Got a negative value for `branched_error_if(..., index=...)`, which is not supported."
        )
    if np.any(message_index >= len(msgs)):
        maxval = np.max(message_index).item()
        return (
            f"Got value {maxval} for `branched_error_if(..., index=...)`, "
            f"which is not a valid index given `len(msgs)={len(msgs)}`."
        )
    if message_index.shape == ():
        # Common scalar case
        return msgs[int(message_index.item())]
    # Batched case, report which batch element had the error + potentially report
    # multiple errors.
    output: list[str] = []
    for index in zip(*np.nonzero(pred), strict=False):
        index_ = tuple(np.asarray(i).item() for i in index)
        msg = msgs[int(message_index[index_].item())]
        output.append(f"Batch index {index_} had error:\n{msg}")
    return "\n\n".join(output)


@filter_custom_jvp
def _error(x: PyTree, pred: PyTree, index: PyTree, *, msgs: Sequence[str]) -> PyTree:
    """Return ``x``, raising at run time where ``pred`` holds."""

    def raises(_pred: PyTree, _message_index: PyTree) -> PyTree:
        """Raise the selected message."""
        raise _RunTimeCheckError(_get_message(_pred, _message_index, msgs))

    def tpu_msg(_out: PyTree, _pred: PyTree, _message_index: PyTree) -> PyTree:
        """Show the message where raising is not supported, and return dummies."""
        msg = _get_message(_pred, _message_index, msgs)
        # `print` doesn't work; nor does `jax.debug.print`.
        # But both `input` and `jax.debug.breakpoint` do. The former allows us to
        # actually display something to the user.
        input(msg + _TPU_MSG)
        # We do the tree_map inside the pure_callback, not outside, so that `out`
        # has a data dependency and doesn't get optimised out.
        return jtu.tree_map(_nan_like, _out)

    def handle_error() -> PyTree:
        """Run the raising callback."""
        out = jax.pure_callback(raises, struct, pred, index, vmap_method="broadcast_all")
        # If we make it this far then we're on the TPU, which squelches runtime
        # errors and returns dummy values instead.
        return jax.pure_callback(tpu_msg, struct, out, pred, index, vmap_method="broadcast_all")

    struct = jax.eval_shape(lambda: x)
    return lax.cond(unvmap_any(pred), handle_error, lambda: x)


# Use a custom_jvp to put the lax.cond outside of AD.
# This is needed as (a) lax.cond will unnecessarily promote symbolic
# zeros to non-symbolic-zeros, and we'd really like to avoid that, and (b) we need to
# wrap our pure_callbacks in custom JVP rules.
def _error_jvp(primals: PyTree, tangents: PyTree, *, msgs: Sequence[str]) -> tuple[PyTree, Any]:
    """Check the primal and pass the tangent through."""
    x, pred, index = primals
    tx, _, _ = tangents
    return _error(x, pred, index, msgs=msgs), tx


_error.def_jvp(_error_jvp)


def error_if(x: PyTree, pred: PyTree, msg: str) -> PyTree:
    """Return ``x``, raising ``msg`` at run time where ``pred`` is true. Holds under ``jit``.

    The check runs after ``x`` is computed and before the returned value is used; if the
    returned value is unused, the check is removed with it.

    Args:
        x: A pytree containing at least one array, returned unchanged.
        pred: A scalar or array boolean predicate; under ``vmap``, an error is raised if any
            batch element is true. Non-scalar predicates report each failing index.
        msg: The error message.

    Returns:
        ``x``.
    """
    return branched_error_if(x, pred, 0, [msg])


def branched_error_if(x: PyTree, pred: PyTree, index: PyTree, msgs: Sequence[str]) -> PyTree:
    """As ``error_if``, raising ``msgs[index]``; under ``vmap`` every failing element's message.

    Args:
        x: A pytree containing at least one array, returned unchanged.
        pred: A scalar or array boolean predicate.
        index: An integer scalar or array selecting the message (broadcast to ``pred``'s shape).
        msgs: The messages.

    Returns:
        ``x``.

    Raises:
        ValueError: If ``x`` contains no array to attach the check to.
    """
    # Short-circuit if the predicate is known-falsey at compile time, no need to include
    # this in the graph.
    with jax.ensure_compile_time_eval():
        tracepred = pred if isinstance(pred, bool) else unvmap_any(pred)
        if not isinstance(tracepred, jax.core.Tracer):
            if isinstance(tracepred, jax.Array):
                tracepred = tracepred.item()
            assert type(tracepred) is bool  # noqa: S101  # the reference's invariant
            if tracepred is False:
                return x
    dynamic_x, static_x = partition(x, is_array)
    flat = jtu.tree_leaves(dynamic_x)
    if len(flat) == 0:
        raise ValueError("No arrays to thread error on to.")
    pred_arr = jnp.asarray(pred)
    index_arr = jnp.broadcast_to(jnp.asarray(index), jnp.shape(pred_arr))
    dynamic_x = _error(dynamic_x, pred_arr, index_arr, msgs=msgs)
    return combine(dynamic_x, static_x)
