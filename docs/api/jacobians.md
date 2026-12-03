# Jacobians

`substrax.jacobians` builds Jacobians a block or a chunk at a time, so the caller sets how much
memory the build takes. A residual made of per-point terms, each with nested derivatives of a
network, is the case it is for. Forward mode over every basis vector of the stacked residual
carries every point's inner values in each of its `n` passes, which is `n` times the memory of
the residual itself.

```python
import jax
import jax.numpy as jnp

from substrax.jacobians import block_jacobian


def point_residual(theta, x):
    u = lambda x: theta[0] * x**3 + theta[1] * x**2
    return jnp.stack([jax.grad(jax.grad(u))(x) - 1.0])


theta = jnp.array([0.5, -1.0])
xs = jnp.linspace(0.0, 1.0, 1000)
jac = block_jacobian(point_residual, theta, xs, batch_size=100)  # (1000, 1, 2)
jac.reshape(-1, theta.shape[0])  # the Jacobian of the stacked residual, (1000, 2)
```

`block_jacobian(residual_fn, params, blocks, *, mode, batch_size)` differentiates
`residual_fn(params, block)` for each block along the leading axis of `blocks`. `mode="auto"` is
reverse mode when a block has fewer residuals than there are parameters and forward mode
otherwise, the rule of `brentyi/jaxls`'s per-cost Jacobians, which this function ports.

`materialize_linear_map(linear_fn, size, dtype, *, batch_size)` returns the matrix of a linear
map, column `j` being the map applied to the `j`-th basis vector. It serves a residual that is
not split into blocks: materialize the map `jax.linearize` returns. It also serves any operator
given as a matrix-vector product, such as a Hessian-vector product.

| `batch_size` | Build | Reverse pass through the build |
| --- | --- | --- |
| `None` | one `jax.vmap` over every block or column | stores every block's or column's inner values |
| an int | `jax.lax.map` over chunks of that size | each chunk is rematerialized (`jax.checkpoint`), so only the chunks' inputs are stored |

Both functions work under `jax.jit`, `jax.vmap` (over a batch of problems), `jax.grad` and
`jax.jvp`. The blockwise and chunked results equal the whole Jacobian, up to the order in which
sums inside one block are accumulated.

::: substrax.jacobians
