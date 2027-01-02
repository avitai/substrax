"""Autograd-safe elementary math primitives for JAX.

Provides singularity-safe, ``NaN``-preserving, second-order-differentiable elementary operations
that compose cleanly under ``jax.jit``, ``jax.vmap``, forward- and reverse-mode autodiff, and
Flax NNX tree mode without adding external runtime dependencies beyond JAX.

The rescaled norm family (``pow2_divisor``, ``scaled_norm_pair``, ``scaled_norm``, ``safe_hypot``,
``safe_asinh``) implements exact radix-2 exponent scaling (Anderson 2017, *ACM Trans. Math. Softw.*
44(1), doi:10.1145/3061665; Blue 1978, *ACM Trans. Math. Softw.* 4(1), 15-23; Higham 2002,
*Accuracy and Stability of Numerical Algorithms*, 2nd ed., §27.4) in unsigned integer bit space.
The custom-JVP angular inverse primitives (``safe_arccos``, ``safe_arcsin``, ``safe_atan2``)
combine exact-primal degenerate-branch predicates with difference-of-squares endpoint factorization
and power-of-two rescaling for overflow-free float32/float64 differentiation.
"""

from substrax.math.dtypes import (
    as_bool_mask,
    promote_dtype,
    promote_dtypes,
    sanitize_masked_nonfinite,
    working_float_dtype,
)
from substrax.math.eigh import eigh
from substrax.math.extrema import safe_max, safe_min
from substrax.math.qr import qr
from substrax.math.safe import (
    floor_at,
    frexp,
    masked_mean,
    pow2_divisor,
    safe_arccos,
    safe_arcsin,
    safe_asinh,
    safe_atan2,
    safe_divide,
    safe_hypot,
    safe_log,
    safe_norm,
    safe_root,
    safe_sqrt,
    scaled_norm,
    scaled_norm_pair,
    scaled_norm_ratio,
)
from substrax.math.spd import matrix_inv_sqrtm, matrix_log_spd, matrix_sqrtm
from substrax.math.svd import singular_values


__all__ = [
    "as_bool_mask",
    "eigh",
    "floor_at",
    "frexp",
    "masked_mean",
    "matrix_inv_sqrtm",
    "matrix_log_spd",
    "matrix_sqrtm",
    "pow2_divisor",
    "promote_dtype",
    "promote_dtypes",
    "qr",
    "safe_arccos",
    "safe_arcsin",
    "safe_asinh",
    "safe_atan2",
    "safe_divide",
    "safe_hypot",
    "safe_log",
    "safe_max",
    "safe_min",
    "safe_norm",
    "safe_root",
    "safe_sqrt",
    "sanitize_masked_nonfinite",
    "scaled_norm",
    "scaled_norm_pair",
    "scaled_norm_ratio",
    "singular_values",
    "working_float_dtype",
]
