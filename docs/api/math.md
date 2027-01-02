# Math

`substrax.math` provides singularity-safe, `NaN`-preserving, second-order-differentiable
elementary math primitives, strict-promotion dtype helpers (`promote_dtype`, `promote_dtypes`,
`working_float_dtype`), and masked non-finite sanitization (`as_bool_mask`,
`sanitize_masked_nonfinite`) built strictly on `jax` and `jax.numpy` (zero external dependencies
beyond JAX).

Every primitive follows three invariants:

1. **Degenerate-branch predicates preserve `NaN` and domain errors.** Predicates match the exact
   singularity (`x == 0.0`, `abs(x) == 1.0`, `(x == 0.0) & (y == 0.0)`) so `NaN` and out-of-domain
   inputs propagate `NaN` instead of silently collapsing to `0.0`.
2. **Exact primals with zero additive epsilon bias.** No `eps` is added to denominators or
   radicands, preserving full `float64` accuracy away from singularities and compiling Euclidean
   norms to a single `sqrt` instruction.
3. **Full transform compatibility.** Every function composes cleanly under `jax.jit`, `jax.vmap`,
   `jax.jvp`, `jax.grad`, `jax.hessian`, and Flax NNX tree mode (`nnx.jit(..., graph=False)`).

```python
import jax
import jax.numpy as jnp

from substrax.math import (
    masked_mean,
    pow2_divisor,
    safe_atan2,
    safe_divide,
    safe_log,
    safe_norm,
    scaled_norm,
    scaled_norm_pair,
    scaled_norm_ratio,
)

zero = jnp.zeros(3)
assert float(safe_norm(zero)) == 0.0
assert jnp.all(jax.grad(safe_norm)(zero) == 0.0)

huge = jnp.array([1e30, 1e30, 0.0], dtype=jnp.float32)
assert jnp.isfinite(scaled_norm(huge))
divisor, scaled = scaled_norm_pair(huge)
assert float(divisor * scaled) == float(scaled_norm(huge))
assert jnp.isclose(scaled_norm_ratio(huge, huge), 1.0)
assert float(pow2_divisor(jnp.float32(3.5))) == 2.0

assert tuple(float(g) for g in jax.grad(safe_atan2, argnums=(0, 1))(0.0, 0.0)) == (0.0, 0.0)
assert float(safe_divide(1.0, 0.0)) == 0.0
assert float(safe_log(0.0)) == 0.0
assert float(jax.grad(safe_log)(0.0)) == 0.0
```

## Position-Based Extrema

`safe_min` and `safe_max` compute minimum and maximum reductions along `axis` (any integer type,
a sequence of integers, or `None`, with optional `keepdims`) by selecting the extremum by position
(`argmin` / `argmax` followed by `take_along_axis`). In JAX up to 0.12.2, the JVP rule of
`lax.reduce_min` and `lax.reduce_max` selects entries equal to the reduced extremum and divides
by their count; under `jax.jit`, XLA can compute the reduced array in two fusions with different
rounding so no entry matches (evaluating `0 / 0` and returning `NaN`) or the wrong entry matches
(returning a finite gradient that is completely wrong; `jax-ml/jax#41706`, `jax-ml/jax#43431`).
On an RTX 4090 with CUDA 12 and JAX 0.12.1, Chamfer distance with `jnp.min` returned `NaN` in
4 of 60 runs (against 0 and max relative error `5.5e-8` with `safe_min`), while largest pairwise
distance with `jnp.max` returned 0 `NaN`s yet reached relative error `1.0` (against `3.5e-8` with
`safe_max`), so checking for `NaN` alone is not enough.

Differentiating through the selected position avoids that equality check and matches
`gradient_convention='first'` (`jax-ml/jax#43563`) and PyTorch `max(dim)`: at exact ties, the
gradient goes to the first extremum in row-major order along the reduced axes (a valid
subgradient, not shared across ties). Values match `jnp.min` and `jnp.max`, including `NaN`
propagation. Maxima used only to scale or centre an input do not need position-based selection:
wrap the input in `jax.lax.stop_gradient` before taking `jnp.max`. Once the supported JAX floor
includes `gradient_convention='first'`, `safe_min` and `safe_max` can be removed in its favour.

```python
import jax
import jax.numpy as jnp

from substrax.math import safe_max, safe_min


@jax.jit
def chamfer_row_min(x: jax.Array, y: jax.Array) -> jax.Array:
    diff = x[:, None, :] - y[None, :, :]
    sq_dist = jnp.sum(diff * diff, axis=-1)
    return jnp.mean(safe_min(sq_dist, axis=1))


x = jnp.array([[0.0, 0.0], [1.0, 0.0]], dtype=jnp.float32)
y = jnp.array([[0.5, 0.0], [2.0, 0.0]], dtype=jnp.float32)
grad_x = jax.grad(chamfer_row_min)(x, y)
assert jnp.all(jnp.isfinite(grad_x))
assert float(safe_max(jnp.array([1.0, 3.0, 2.0]))) == 3.0
```

## Symmetric Positive-Definite Matrix Functions

`matrix_sqrtm`, `matrix_inv_sqrtm`, and `matrix_log_spd` apply an explicit **absolute** eigenvalue
floor `max(lambda, eps)` (`eps=1e-8` by default) rather than the zero-epsilon rule of the scalar
primitives above. Because `max(lambda, eps)` has a kink at `lambda == eps`, derivatives are exact
to all orders away from the kink (including repeated active, repeated floored, and mixed
active/floored spectra) and remain finite at the kink. All matrix multiplications run under
`jax.default_matmul_precision("float32")` (highest precision, no TF32/bfloat16 truncation).

## Hermitian Eigendecomposition and Singular Values

`eigh` wraps `jax.lax.linalg.eigh` with a zero-matrix shift guard so all-zero slices never reach
cuSOLVER `syevd` / `heevd` unshifted (avoiding uninitialized workspace `NaN`s on NVIDIA GPUs,
<https://github.com/cupy/cupy/issues/6539>) while preserving bitwise equality for nonzero inputs.
It is shared by `singular_values` and the SPD matrix functions (`matrix_sqrtm`, `matrix_inv_sqrtm`,
`matrix_log_spd`).

`singular_values` computes descending singular values accurately and in batches across GPU, CPU,
and TPU backends via `jax.lax.platform_dependent`. On CUDA and ROCm it avoids the GPU Jacobi SVD
solver (`gesvdj`) by embedding `A` into the Jordan-Wielandt cyclic symmetric (or Hermitian) matrix
`[[0, A], [A^H, 0]]` and calling `eigh(..., implementation=EighImplementation.QR)` (Marques, Demmel,
and Vasconcelos 2020, <https://doi.org/10.1145/3361746>); CPU and TPU keep
`jax.lax.linalg.svd(..., compute_uv=False)`. Error is relative to the largest singular value
`s_max` and the embedding uses roughly four times the memory of a square input, so callers reading
only the smallest singular value of ill-conditioned matrices should keep `jnp.linalg.svd`.

## Reduced QR Factorization

`qr` computes reduced `jnp.linalg.qr` with a `custom_jvp` rule mirroring JAX's `_thin_qr_jvp` and
`qr_jvp_rule` (`jax/_src/lax/linalg.py`) with explicit `jax.lax.Precision.HIGHEST` on every matrix
product, preserving full `float32` precision on NVIDIA GPUs through `grad(jit(f))`,
`grad(checkpoint(f))`, `lax.scan`, and higher-order derivatives.

```python
import jax
import jax.numpy as jnp

from substrax.math import qr


@jax.jit
def r_frobenius_sq(a: jax.Array) -> jax.Array:
    _, r = qr(a)
    return jnp.sum(r * r)


a = jnp.array([[3.0, 1.0], [4.0, 2.0], [0.0, 1.0]], dtype=jnp.float32)
grad_a = jax.grad(r_frobenius_sq)(a)
assert jnp.allclose(grad_a, 2.0 * a, rtol=1e-6, atol=1e-6)
```

::: substrax.math
