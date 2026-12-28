# Control flow

`substrax.control_flow` runs loops whose number of steps depends on the data, and keeps them
differentiable under `jax.jit` and `jax.vmap`. `jax.lax.while_loop` has no reverse-mode
derivative. The `checkpointed` loop here has one, with memory bounded by a fixed number of
checkpoints.

```python
import jax
import jax.numpy as jnp

from substrax.control_flow import while_loop


def cond_fun(carry):
    step, x = carry
    return x < 10.0


def body_fun(carry):
    step, x = carry
    return step + 1, 1.5 * x


@jax.grad
def final_value(x0):
    _, x = while_loop(cond_fun, body_fun, (0, x0), kind="checkpointed", max_steps=100)
    return x


final_value(jnp.array(1.0))  # 1.5 ** 6: six steps from 1.0 reach 11.39
```

| `kind` | Forward mode | Reverse mode | Cost |
| --- | --- | --- | --- |
| `"lax"` | yes | no | `lax.while_loop` |
| `"checkpointed"` | no | yes | `checkpoints` copies of the carry; steps between checkpoints are recomputed on the backward pass (online treeverse, Stumm and Walther 2010, Wang and Moin 2009) |
| `"bounded"` | yes | yes | needs `max_steps`; a tree of nested `lax.scan`s of `base` steps each, so time and memory grow with `max_steps` |

`checkpoints=None` derives the count from `max_steps`, about `sqrt(2 * max_steps)`, which keeps
recomputation optimal for that many steps. `checkpoints=max_steps` stores every step.

`scan(f, init, xs, length, *, buffers, kind, checkpoints, remat)` is `lax.scan` with `kind="lax"`,
and with `kind="checkpointed"` the same scan run as a checkpointed loop. `checkpoints="all"` stores
every step. Passing `remat=RematConfig(policy=..., checkpoint_name_tag=..., prevent_cse=False)`
wraps each scan step with `jax.checkpoint` (and optional `jax.ad_checkpoint.checkpoint_name` carry
tagging) for both `"lax"` and `"checkpointed"` lowerings.

For stacks of homogeneous Flax NNX layers, `create_nnx_stack(factory, count, *, rngs)` builds a
vectorized stack along axis `0` via `nnx.split_rngs` + `nnx.vmap`, and
`scan_nnx_stack(layers, init_carry, step_fn, *, xs, const_args, static_args, length, remat)` runs
a single `jax.jit`-cached scan reconstructing each layer with `nnx.merge(..., copy=True)` across
both Graph Mode and Tree Mode (`graph=False`).

## Buffers

`buffers` selects arrays in the carry that the body writes once per location, such as a
solution saved at output times. Inside the loop they support only `buf[i]` and
`buf.at[i].set(x, pred=...)`. Under `vmap`, the select that holds a finished batch element in
place moves inside the write, so XLA updates the buffer in place instead of copying it on every
step. The checkpointed loop also leaves buffers out of its checkpoints.

Two rules hold for buffers, and the loop does not check them. Never write a location twice,
including before the loop. Only read a location already written. Breaking either gives wrong
gradients without an error. `buffer_at_set(buffer, i, x, pred=...)` performs the same write on a
plain array, for running a body function outside a loop.

## Batching and transforms

The loop's predicate is `unvmap_any(cond_fun(carry))`, so under `vmap` the loop runs until every
batch element is done and each finished element stays unchanged. `unvmap_any`, `unvmap_all` and
`unvmap_max` are `jnp.any`, `jnp.all` and `jnp.max` that also reduce over the batch.

`nondifferentiable` raises if its argument is differentiated, `nondifferentiable_backward` if it
is differentiated in reverse mode, `nonbatchable` if it is batched, and `nontraceable` under any
transform. The checkpointed loop's backward pass respects `nondifferentiable` and
`nondifferentiable_backward` inside the body, and does not differentiate a carry entry no input
perturbs.

## Chunked mapping

`map_in_chunks(fn, xs, batch_size, *, shared=None)` maps `fn` along the leading axis of a pytree
`xs`. When `batch_size` is `None`, it runs a single `jax.vmap`. When `batch_size` is a positive
integer, it runs `jax.lax.map(jax.checkpoint(fn), xs, batch_size=batch_size)` so reverse-mode
differentiation stores each chunk's inputs rather than all chunks' intermediates, and trailing
partial chunks run without padding. When loop-invariant operands are passed via `shared` (calling
`fn(x, shared)`), narrow floating leaves (`bfloat16` or `float16`) are promoted with
`substrax.math.working_float_dtype` outside the loop and cast back inside the checkpointed body so
reverse-mode scan cotangents accumulate in `float32` rather than stagnating (`jax-ml/jax#27144`).
`check_batch_size(batch_size)` validates `None` or a positive PEP 357 integer via
`substrax.validation.validate_positive_int`, returning `None` or a plain Python `int`.

## Runtime checks

`error_if(x, pred, msg)` and `branched_error_if(x, pred, index, msgs)` check a scalar or array
boolean predicate `pred` at run time while passing `x` and its derivatives through unchanged when
every entry of `pred` is `False`. Checks whose predicate is statically `False` at trace time are
elided from the compiled program.

- **Trace-time error:** `ValueError` is raised at trace time only when `x` contains no JAX array
  to attach the check to (`"No arrays to thread error on to."`).
- **CPU and GPU run-time error:** A failed check raises `_RunTimeCheckError` inside the host
  callback, which JAX surfaces as `jax.errors.JaxRuntimeError` on eager calls and first (cold)
  `jax.jit` calls, or as `ValueError` (`CpuCallback error calling callback`) on cached `jax.jit`
  executable calls (verified on JAX 0.12.1). Non-scalar predicates report each failing index
  alongside its selected message.
- **TPU run-time behaviour:** Because the TPU runtime does not support raising Python exceptions
  from host callbacks, a failed check displays the message via `input()`, waits for interactive
  confirmation (or blocks indefinitely when non-interactive), and returns dummy values (`NaN` for
  floating-point arrays, the integer maximum for integer arrays, and `True` for boolean arrays).

The loop family is ported from `patrick-kidger/equinox` at `b112222` (Apache-2.0); each module's
docstring names its source lines.

::: substrax.control_flow
