"""One Jacobian per block of a residual, by the mode the block's shape favours."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import jax
import numpy as np

from substrax.control_flow import check_batch_size, map_in_chunks
from substrax.typing import PyTree


JacobianMode = Literal["auto", "forward", "reverse"]
_MODES: tuple[str, ...] = ("auto", "forward", "reverse")


def _check_blocks(blocks: PyTree) -> None:
    """Refuse ``blocks`` unless every leaf shares one non-zero leading (block) axis."""
    leaves = jax.tree.leaves(blocks)
    if not leaves or any(np.ndim(leaf) < 1 for leaf in leaves):
        msg = "blocks must be a pytree of arrays with a leading block axis"
        raise ValueError(msg)
    counts = {np.shape(leaf)[0] for leaf in leaves}
    if len(counts) != 1 or 0 in counts:
        msg = f"every leaf of blocks needs the same, non-zero leading length, got {sorted(counts)}"
        raise ValueError(msg)


def _block_size(residual_fn: Callable[..., jax.Array], params: jax.Array, blocks: PyTree) -> int:
    """The length of one block's residual vector, refusing a residual that is not a vector."""
    first = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(np.shape(leaf)[1:], leaf.dtype), blocks)
    out = jax.eval_shape(residual_fn, jax.ShapeDtypeStruct(params.shape, params.dtype), first)
    if len(out.shape) != 1:
        msg = f"residual_fn must return a one-dimensional residual per block, got {out.shape}"
        raise ValueError(msg)
    return out.shape[0]


def _check_arguments(params: jax.Array, mode: str, batch_size: int | None) -> int | None:
    """Refuse an unknown ``mode``, an invalid ``batch_size`` or ``params`` that is not a vector."""
    if mode not in _MODES:
        msg = f"mode must be one of {_MODES}, got {mode!r}"
        raise ValueError(msg)
    checked_batch_size = check_batch_size(batch_size)
    if np.ndim(params) != 1:
        msg = f"params must be a one-dimensional array, got shape {np.shape(params)}"
        raise ValueError(msg)
    return checked_batch_size


def block_jacobian(
    residual_fn: Callable[[jax.Array, PyTree], jax.Array],
    params: jax.Array,
    blocks: PyTree,
    *,
    mode: JacobianMode = "auto",
    batch_size: int | None = None,
) -> jax.Array:
    """Jacobian of each block's residual with respect to ``params``, stacked over the blocks.

    A residual that is a stack of per-block residuals (``residual_fn(params, block)`` for every
    block along the leading axis of ``blocks``) has a Jacobian made of one ``(k, n)`` matrix per
    block. Computing them one block at a time costs the inner values of one block per derivative
    pass, where forward mode over the whole stacked residual carries all of them in each of its
    ``n`` passes. ``mode="auto"`` picks reverse mode when a block has fewer residuals than there
    are parameters (``k < n``) and forward mode otherwise, as ``jaxls`` does
    (``src/jaxls/_problem.py:788-794`` at ``50a58be``) and as the JAX autodiff cookbook advises
    (forward mode for tall Jacobians, reverse mode for wide ones).

    Args:
        residual_fn: ``(params, block) -> residuals``, a one-dimensional array of length ``k``.
        params: One-dimensional parameter vector of length ``n``.
        blocks: Pytree of arrays whose leading axis indexes the blocks.
        mode: ``"auto"``, ``"forward"`` (``jax.jacfwd``) or ``"reverse"`` (``jax.jacrev``).
        batch_size: ``None`` computes every block in one ``jax.vmap``; an int computes that many
            blocks at a time in a loop, each chunk rematerialized under differentiation.

    Returns:
        Array of shape ``(number of blocks, k, n)``; reshaped to ``(-1, n)`` it is the Jacobian
        of the stacked residual.

    An invalid ``mode`` or non-positive ``batch_size``, ``params`` that is not one-dimensional,
    ``blocks`` with no common leading axis, or a block residual that is not one-dimensional
    raises ``ValueError`` before anything is traced; a ``bool``, non-integer, or traced
    ``batch_size`` raises ``TypeError``.
    """
    checked_batch_size = _check_arguments(params, mode, batch_size)
    _check_blocks(blocks)
    k = _block_size(residual_fn, params, blocks)
    reverse = mode == "reverse" or (mode == "auto" and k < params.shape[0])
    differentiate = jax.jacrev if reverse else jax.jacfwd

    def one_block(block: PyTree, shared_params: jax.Array) -> jax.Array:
        return differentiate(residual_fn)(shared_params, block)

    return map_in_chunks(one_block, blocks, checked_batch_size, shared=params)
