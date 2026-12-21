# Solver

`substrax.solver` provides traced solver status codes and implicit-differentiation tangent guards
with zero external dependencies beyond `jax`, `jax.numpy`, and `numpy`:

- `Status`: append-only `IntEnum` outcome codes (`SUCCESS`, `TERMINATED`, `STALLED_SUCCESS`,
  `MAX_ITERS`, `STALLED`, `NONFINITE`, `CONVERGENCE_FAILURE`, `LINEAR_SOLVE_FAILED`,
  `STEP_TOO_SMALL`, `INITIAL_FAILURE`, `PRIMAL_INFEASIBLE`, `DUAL_INFEASIBLE`, `DEFAULT`) whose
  `int32` values travel across `jax.jit` and `jax.vmap` without host synchronization or per-outcome
  recompilation.
- `is_successful(status)` and `combine_statuses(first, second)`: traced boolean and composition
  operations over scalar or batched integer status arrays (refusing booleans and non-integers with
  `TypeError`).
- `message(status)`: host-boundary human-readable description of a concrete scalar or batched
  integer status.
- `guard_unconverged_tangents(value, is_converged)`: `@jax.custom_jvp` guard taking a 0-D scalar
  boolean `is_converged` flag (batch across instances with `jax.vmap`), returning `value` unchanged
  on device without host synchronization while poisoning first- and higher-order derivatives to
  `NaN` whenever `~is_converged`.
- `guard_nonfinite_tangents(value)`: single-argument `@jax.custom_jvp` guard whose primal body is
  a pure linear identity (`return value`) and whose `defjvp` rule poisons first- and higher-order
  derivatives to `NaN` whenever any entry of `value` is non-finite. Because the primal body emits
  no non-linear `is_finite` or `reduce_and` primitives, linear tangent solvers passed to
  `jax.lax.custom_root` transpose cleanly under deferred reverse-mode differentiation.
- `nan_when_false(condition, value)`: returns `value` where `condition` holds and `NaN` elsewhere
  without materializing an eager `NaN` constant on the masked branch, keeping `jax.debug_nans(True)`
  green whenever all entries of `condition` are `True`.
- `select_converged_or_fallback(solve_fn, args, fallback)`: `@jax.custom_jvp` wrapper that selects
  between a solver's converged output and a fallback pytree while masking solver input tangents by
  `is_converged` before linearization, preventing `0 * NaN` cotangent leakage into shared parameters
  without evaluating `solve_fn` more than once.

## Masking unconverged batch lanes for shared parameters

Because `@jax.custom_jvp` rules define a linear tangent map (`v_dot -> scale * v_dot`), reverse-mode
transposition multiplies incoming cotangents by `scale`. Masking a refused batch lane on the output
alone (`jnp.where(ok, loss(x_star), 0.0)`) feeds a `0.0` cotangent into `0.0 * NaN = NaN` for any
parameter `theta` shared across the batch. Detach refused lanes on the **input** before the guarded
solve using JAX's double-`where` pattern:

```python
import jax
import jax.numpy as jnp

from substrax.solver import Status, guard_unconverged_tangents, is_successful

status = jnp.asarray([Status.SUCCESS, Status.STALLED_SUCCESS, Status.MAX_ITERS], dtype=jnp.int32)
assert jax.vmap(is_successful)(status).tolist() == [True, True, False]


def masked_batch_loss(theta: jax.Array, scales: jax.Array, statuses: jax.Array) -> jax.Array:
    def lane(scale: jax.Array, code: jax.Array) -> jax.Array:
        ok = is_successful(code)
        theta_lane = jnp.where(ok, theta, jax.lax.stop_gradient(theta))
        x_star = guard_unconverged_tangents(scale * theta_lane, ok)
        return jnp.where(ok, x_star**2, 0.0)

    return jnp.sum(jax.vmap(lane)(scales, statuses))


grad_theta = jax.grad(masked_batch_loss)(
    jnp.float32(2.0),
    jnp.array([1.0, 3.0, 5.0], dtype=jnp.float32),
    status,
)
assert float(grad_theta) == 40.0
```

::: substrax.solver

::: substrax.solver.status

::: substrax.solver.implicit
