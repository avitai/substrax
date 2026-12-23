# Checkpoint

`substrax.checkpoint` is one checkpoint store over
[Orbax](https://orbax.readthedocs.io) V1 (`orbax.checkpoint.v1`): step-addressed, pickle-free,
with retention delegated to `orbax.checkpoint.v1.training.Checkpointer`. A checkpoint is a step
holding named items, the things a training loop owns (`model`, `optimizer`, `rng`,
`data_iterator`, `extensions`), beside one `CheckpointMetadata` JSON record.

```python
from flax import nnx
from substrax.checkpoint import OrbaxCheckpointStore

with OrbaxCheckpointStore("checkpoints", max_to_keep=5, best=("loss", "min")) as store:
    store.save(100, {"model": nnx.state(model), "rng": key}, epoch=2, metrics={"loss": 0.42})
    checkpoint = store.restore(100, templates={"model": nnx.state(model)})
    nnx.update(model, checkpoint.items["model"])
    best = store.best_step("loss")
```

Every item is written as a native Orbax V1 checkpointable carrying arrays, typed PRNG keys, and
plain-Python leaves (ints, strings, booleans, lists) alike, and `metadata` and `dtypes` are
written with `orbax.checkpoint.v1.handlers.JsonHandler`, so restoring a checkpoint never executes
code. Restoring onto templates places every array on its template leaf's device, whatever topology
the checkpoint was written on; an item without a template comes back as stored.

## Preservation and Asynchronous Persistence

Retention composes Orbax V1's native `LatestN(max_to_keep)` and optional `BestN(n=1)` policies
through `AnyPreservationPolicy` when `best=(metric, mode)` is configured (`mode` is `"min"` or
`"max"`). Tied best values preserve the newest tied step, unscored steps qualify only for newest
retention, and non-finite ranking metrics are refused before any storage mutation.

`save_async` captures caller metadata and hands arrays to Orbax V1's native
`save_checkpointables_async` worker so subsequent training steps (including donated buffer updates)
can overlap with background persistence. Call `wait_until_finished()` or close the store to
observe completion and propagate background write errors; reads and subsequent write admissions
also drain any pending save first.

## Dtype Safety

A template never changes a saved array's dtype silently. Orbax casts every array to its
template leaf's dtype, so a float64 array restored onto a float32 template, or a float32 model
onto a bfloat16 one, would lose precision or change without a word. `save` and `save_async` write
every array's dtype, by item and leaf path, as a `dtypes` JSON checkpointable beside the metadata
record (so `best_step` reads stay small), and `restore` compares each template leaf against it
before reading any array, raising `CheckpointDtypeMismatchError` with a `DtypeMismatch` (item,
leaf, saved and restored dtype) for every differing array. An item restored without a template is
compared after it is read: while jax's x64 mode is off, jax creates a 64-bit array at 32 bits,
and the error says how to enable x64. `restore(..., cast_dtypes=True)` accepts the cast in either
case. Template leaves may be arrays or `jax.ShapeDtypeStruct`; a typed PRNG key compares by its
`uint32` data, as Orbax stores it, and strings and Python numbers are not compared. A checkpoint
written without the `dtypes` item is compared against Orbax V1's per-item `metadata` instead.

## Write Rules and Format Checks

Writes are strict: completed steps are immutable (writing an existing step is always refused
before mutating storage; callers write a strictly newer step or explicitly call `delete(step)`
first), a step below the latest is refused, and a step Orbax declines raises. Every refusal is a
`CheckpointNotWrittenError` naming the step, the latest step, and the reason. Nothing is
created before the first save, and `resolve_checkpoint_dir` picks a run's directory without
creating it.

A checkpoint whose metadata names another format, another producer, or another version number is
refused with `UnsupportedCheckpointError` naming what it holds, rather than read as this one.

::: substrax.checkpoint
