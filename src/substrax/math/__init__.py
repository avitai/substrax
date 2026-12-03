"""Autograd-safe elementary math primitives for JAX.

Provides singularity-safe, ``NaN``-preserving, second-order-differentiable elementary operations
that compose cleanly under ``jax.jit``, ``jax.vmap``, forward- and reverse-mode autodiff, and
Flax NNX tree mode without adding external runtime dependencies beyond JAX.

The rescaled norm family (``_pow2_divisor``, ``scaled_norm``, ``safe_hypot``, ``floor_at``,
``safe_asinh``) is ported from ``timoklein/hyperbolix`` (commit ``96aba0558e``, MIT). The
custom-JVP angular inverse primitives (``safe_arccos``, ``safe_arcsin``, ``safe_atan2``) follow
the exact-primal singularity-guarding pattern of ``jax-md`` (Apache-2.0), refined with
degenerate-branch predicates and exact power-of-two rescaling for overflow-free float32/float64
differentiation.
"""

from substrax.math.safe import (
    floor_at,
    safe_arccos,
    safe_arcsin,
    safe_asinh,
    safe_atan2,
    safe_divide,
    safe_hypot,
    safe_norm,
    safe_root,
    safe_sqrt,
    scaled_norm,
)


__all__ = [
    "floor_at",
    "safe_arccos",
    "safe_arcsin",
    "safe_asinh",
    "safe_atan2",
    "safe_divide",
    "safe_hypot",
    "safe_norm",
    "safe_root",
    "safe_sqrt",
    "scaled_norm",
]
