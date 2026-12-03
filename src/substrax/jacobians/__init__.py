"""Jacobians built one block or one chunk at a time, so memory is bounded and set by the caller.

``block_jacobian(residual_fn, params, blocks, *, mode, batch_size)`` differentiates a residual
defined per block (a point, a factor, a cost term) and returns one Jacobian per block: reverse
mode for a block with fewer residuals than parameters, forward mode otherwise. ``batch_size``
computes that many blocks at a time. ``materialize_linear_map(linear_fn, size, dtype, *,
batch_size)`` turns a linear map, such as the one ``jax.linearize`` returns, into its matrix,
``batch_size`` columns at a time. With a ``batch_size``, each chunk is rematerialized
(``jax.checkpoint``), so a reverse pass through the build keeps one chunk's inner values rather
than every chunk's.

Ported from ``brentyi/jaxls`` (``50a58be``, MIT), ``src/jaxls/_cost.py:107-121`` and
``src/jaxls/_problem.py:786-820``.
"""

from substrax.jacobians.blocks import block_jacobian, JacobianMode
from substrax.jacobians.materialize import materialize_linear_map


__all__ = ["JacobianMode", "block_jacobian", "materialize_linear_map"]
