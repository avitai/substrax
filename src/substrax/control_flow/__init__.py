"""Loops whose number of steps depends on the data, differentiable under ``jit`` and ``vmap``.

``while_loop(cond_fun, body_fun, init_val, *, max_steps, buffers, kind, checkpoints, base)``
lowers to one of three loops: ``kind="lax"`` is ``lax.while_loop`` (forward-mode
differentiable), ``kind="checkpointed"`` is reverse-mode differentiable with bounded memory by
online treeverse checkpointing (Stumm and Walther 2010, Wang and Moin 2009), and
``kind="bounded"`` is a tree of nested scans, differentiable in both modes up to ``max_steps``.
``scan`` is ``lax.scan`` with the checkpointed lowering available. ``buffers`` marks arrays the
body writes once per location, so the write happens in place; outside a loop
``buffer_at_set`` performs the same write on a plain array. ``unvmap_any``, ``unvmap_all`` and
``unvmap_max`` reduce over batch dimensions as well. ``nondifferentiable``,
``nondifferentiable_backward``, ``nonbatchable`` and ``nontraceable`` are identities that refuse
a transform. ``error_if`` and ``branched_error_if`` raise from traced predicates at run time.
``map_in_chunks`` and ``check_batch_size`` map a function over a leading axis either in one
``jax.vmap`` or in ``jax.checkpoint``-rematerialized ``jax.lax.map`` chunks.

The loop, buffer, ``unvmap``, ``nontraceable``, and runtime-error modules are ported from
``patrick-kidger/equinox`` (``b112222``, Apache-2.0), ``equinox/internal/_loop/`` and the parts
of ``equinox`` it uses (each ported module names its source lines); ``chunks.py`` and
``nnx_stack.py`` are original.
"""

from substrax.control_flow.ad import nondifferentiable
from substrax.control_flow.chunks import check_batch_size, map_in_chunks
from substrax.control_flow.common import buffer_at_set, MaybeBuffer
from substrax.control_flow.errors import branched_error_if, error_if
from substrax.control_flow.loop import RematConfig, scan, segmented_remat_scan, while_loop
from substrax.control_flow.nnx_stack import create_nnx_stack, scan_nnx_stack
from substrax.control_flow.nontraceable import (
    nonbatchable,
    nondifferentiable_backward,
    nontraceable,
)
from substrax.control_flow.unvmap import unvmap_all, unvmap_any, unvmap_max


__all__ = [
    "MaybeBuffer",
    "RematConfig",
    "branched_error_if",
    "buffer_at_set",
    "check_batch_size",
    "create_nnx_stack",
    "error_if",
    "map_in_chunks",
    "nonbatchable",
    "nondifferentiable",
    "nondifferentiable_backward",
    "nontraceable",
    "scan",
    "scan_nnx_stack",
    "segmented_remat_scan",
    "unvmap_all",
    "unvmap_any",
    "unvmap_max",
    "while_loop",
]
