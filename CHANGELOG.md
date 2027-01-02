# Changelog

All notable changes to Substrax are tracked here.

This project follows the spirit of [Keep a Changelog](https://keepachangelog.com/)
and uses semantic versioning while the public API stabilizes.

## [Unreleased]

### Added

- `substrax.math`: added position-based `safe_min(x, axis=None, keepdims=False)` and
  `safe_max(x, axis=None, keepdims=False)` selecting extrema via `argmin` / `argmax` followed by
  `take_along_axis` so gradients stay accurate under `jax.jit` instead of failing from
  equality-based `reduce_min` / `reduce_max` JVP masks (`jax-ml/jax#41706`, `jax-ml/jax#43431`),
  where mismatched rounding leaves no entry matching and the gradient can become `NaN`, infinite,
  or zero everywhere across `jit(grad)`, `jacfwd(jit)`, `grad(jit)`, and `grad(jit(checkpoint))`
  (a zero gradient is finite, so a check for `NaN` does not find it), matching
  `gradient_convention='first'` (`jax-ml/jax#43563`) at ties, and raised the declared `numpy`
  floor in `pyproject.toml` to `>=2.2` for `numpy.lib.array_utils.normalize_axis_tuple` (#212).
- `substrax.testing.jaxpr`: added CPU-runnable `find_minmax_equality_gradients(jaxpr)`,
  `assert_no_minmax_equality_gradients(fn, *args, argnums=0, check_jit=True, what="")`, and
  `MinMaxEqualityGradient` to detect live `eq` comparisons against `reduce_min` / `reduce_max`
  results across nested `jit`, `remat2`, `scan`, `cond`, and `while` sub-jaxprs while ignoring
  dead `stop_gradient` maxima, keeping `import substrax.testing` free of `jax` (#212).

## [0.1.57] - 2027-01-02

### Added

- `substrax.math`: added `qr(a)` wrapping reduced `jnp.linalg.qr` with a recursive `custom_jvp`
  rule matching JAX's `_thin_qr_jvp` and `qr_jvp_rule` with explicit `jax.lax.Precision.HIGHEST`
  on every matrix product so derivatives keep full precision under `grad(jit(f))`,
  `grad(checkpoint(f))`, `lax.scan`, and Hessian-vector products on NVIDIA GPUs (#207).
- `substrax.math`: added zero-matrix-safe `eigh(a, *, lower=True, symmetrize_input=True,
  implementation=None)` checking the triangle read by the solver, shifting zero slices by the
  identity before invoking `jax.lax.linalg.eigh`, and subtracting the solver's stopped-gradient
  eigenvalues to prevent cuSOLVER 11.7.5.82 uninitialized workspace `NaN`s on NVIDIA GPUs while
  returning exact zeros on small matrices, and routed `singular_values` and the SPD matrix
  functions (`matrix_sqrtm`, `matrix_inv_sqrtm`, `matrix_log_spd`) through it (#205).
- `substrax.math`: added `singular_values(a)` returning descending singular values accurately and
  in batches across GPU, CPU, and TPU via `jax.lax.platform_dependent`, using the Jordan-Wielandt
  cyclic symmetric/Hermitian embedding `[[0, A], [A^H, 0]]` with QR `substrax.math.eigh` on CUDA
  and ROCm (avoiding `gesvdj`, Marques, Demmel, and Vasconcelos 2020) and
  `jax.lax.linalg.svd(..., compute_uv=False)` on CPU and TPU (#205).

### Fixed

- `tests/compute`: expired the worker clock on the task event via a shared `expire_worker_clock`
  fixture (`tests/compute/conftest.py`), atomically published PID files with `os.replace`, and
  waited for descendant exit with `wait_until` so timeout and process-tree tests no longer race
  interpreter startup on macOS (#209).
- `tests/math/test_safe.py` and `docs/api/math.md`: relaxed two CPU-rounding assertions and the
  `scaled_norm_ratio(huge, huge)` documentation example for GPU `float32` rounding (#205).

### Security

- `uv.lock`: re-locked `nbconvert`, `pyarrow`, and `mlflow` to resolve widened security advisories
  (#203, #204).

## [0.1.56] - 2026-12-29

### Added

- `substrax.testing.accuracy`: added `assert_error_against_baseline(x, baseline, reference, *, factor, what)`
  for narrow-precision checks against an independent same-precision baseline and documented the
  `0.117 * κ` (`bfloat16`) and `0.0146 * κ` (`float16`) limits of `THRESHOLD` in docstrings and
  `docs/api/testing.md` (#188).
- `.github/workflows/python-gates.yml`: extended the `build` job with an unlocked fresh-wheel
  install (`--no-config --refresh`, no constraints file) running on `release`, `schedule`,
  `workflow_dispatch`, and `only-build: true` runs (never ordinary pull requests), checked by the
  existing isolated import step for both `clean` and `fresh` environments, added `only-build` so
  release and canary workflows can invoke the build gate alone, added `flax.nnx` to
  `import-modules`, and replaced the duplicate `fresh-pypi-install` job in
  `.github/workflows/upstream-compat.yml` with a call to `python-gates.yml` (#189).
- `substrax.math`: added `scaled_norm_ratio(x, y, *, axis=None, keepdims=False)` composing
  `scaled_norm_pair`, `safe_divide(..., fill_value=jnp.nan)`, `frexp`, and `jax.numpy.ldexp` in
  `working_float_dtype` with an analytic `custom_jvp` so Euclidean norm ratios and their
  derivatives stay finite across wide scale separations (returning `NaN` with zero gradients at a
  zero denominator) (#192).
- `substrax.control_flow`: added optional keyword-only `shared=None` operand to `map_in_chunks`
  (invoking `fn(x, shared)` when supplied) that promotes narrow floating leaves (`bfloat16` or
  `float16`) with `substrax.math.working_float_dtype` outside the chunk loop and casts back inside
  the checkpointed chunk body so reverse-mode `lax.scan` cotangents accumulate in `float32` without
  changing forward outputs or JVP tangents, and updated `substrax.jacobians.block_jacobian` to
  pass `params` via `shared=params` (#187).
- `substrax.math`: added `scaled_norm_pair(x, *, axis=None, keepdims=False)` returning the LAPACK
  `xLASSQ`-style `(divisor, scaled)` pair (exact power-of-two `stop_gradient` divisor and
  rescaled Euclidean norm with zero value and zero gradient at the zero vector), and implemented
  `scaled_norm` as `divisor * scaled` without duplicating scaling logic so callers forming norm
  ratios or unit directions keep both factors finite even when individual norms exceed `finfo.max`
  (#190).

### Changed

- Dependencies: capped `jax>=0.12.1,<0.12.2`, `jaxlib>=0.12.1,<0.12.2`, and
  `jax[cuda12]>=0.12.1,<0.12.2` until a `flax` release ships commit `b3243f77` for
  `google/flax#5709`, relocked `uv.lock`, and pinned the cap in `tests/ci/test_flax_jax_pair.py`
  (#186).

### Fixed

- `tests/testing/test_accuracy.py`: read `VmHWM` from `/proc/self/status` on Linux (so child
  peak memory does not inherit the parent's `ru_maxrss` across `execve`), converted macOS
  `ru_maxrss` from bytes to KiB, and added a `batch_size=None` positive control to
  `test_mixed_condition_number_never_holds_the_dense_jacobian` (#200).
- `substrax.testing.accuracy`: unified input validation across `forward_error_ratio`,
  `backward_error_ratio`, `assert_error_against_baseline`, and `assert_ulp_against_reference`
  behind one shared pair validator so mismatched pytree structures, mismatched or broadcastable
  leaf shapes, empty pytrees, zero-size leaves (`ValueError`), non-real-floating result leaves, and
  non-real-floating/non-integer reference leaves including complex values (`TypeError`) are refused
  consistently while keeping `x` and `b` structures independent in `backward_error_ratio`, and
  enforced zero-size input leaf refusal in `backward_error_ratio` and `mixed_condition_number`
  through one shared result-leaf validator (#198).
- `substrax.testing.accuracy`: fixed `assert_ulp_against_reference` on scalar `bfloat16` leaves
  (`google-deepmind/chex#475`), enforced per-leaf shape equality and refused empty pytrees and
  zero-size leaves before invoking `chex` (including `()` vs `(1,)` and broadcastable `bfloat16`
  pairs), and checked NaNs leaf-by-leaf so pytrees mixing `bfloat16` and `float16` leaves do not
  raise `DTypePromotionError` (#188).

## [0.1.55] - 2026-12-26

### Added

- `substrax.rng`: exported `NOISE_STREAM` (`"noise"`) and `TIMESTEP_STREAM` (`"timestep"`) stream
  name constants alongside `STANDARD_STREAMS` for call-time `stream_key` draws (#179).
- `substrax.control_flow`: exported `map_in_chunks` and `check_batch_size` from the package root
  (`substrax.control_flow.chunks`) with documentation in `docs/api/control_flow.md` and direct
  tests under `jax.jit`, `jax.vmap`, `jax.grad`, `jax.jvp`, and the `batch_size=None` `vmap` path.

### Breaking

- `substrax.jacobians`: deleted internal module `substrax.jacobians.chunks` (moved to
  `substrax.control_flow.chunks` and exported from `substrax.control_flow`), updating
  `substrax.jacobians.blocks`, `substrax.jacobians.materialize`, and `substrax.testing.accuracy`
  to import `map_in_chunks` and `check_batch_size` from `substrax.control_flow`.

## [0.1.54] - 2026-12-24

### Added

- `substrax.math`: added shared differentiable symmetric positive-definite matrix functions
  `matrix_sqrtm`, `matrix_inv_sqrtm`, and `matrix_log_spd` (`substrax.math.spd`), evaluating
  the cheap one-matmul primal `U diag(f(max(lambda, eps))) U^T` (with absolute eigenvalue
  floor `eps` and `jax.default_matmul_precision("float32")`) from a single eigendecomposition,
  a 4-matmul (`8 d^3`) unscaled self-adjoint Daleckii-Krein linear primitive for first-order
  `jax.jvp` and `jax.grad` across both strictly SPD and floored spectra, and exact
  arbitrary-order derivatives via the unified Riesz-projector decomposition
  `P f(M) P + f(eps) (I - P)` away from the `lambda == eps` kink (#161, #174).
- `substrax.validation`: added shared stdlib-only PEP 357 (`operator.index`) integer validators
  `validate_positive_int(value, name)` and `validate_non_negative_int(value, name)` with
  explicit `bool` refusal, returning plain Python `int` (#180).
- `substrax.math.frexp`: added a subnormal-exact IEEE-754 mantissa/exponent decomposition in
  unsigned integer bit space (using `bitcast_convert_type` and `jax.lax.clz`, with a custom JVP
  matching `jax.numpy.frexp`) that matches `numpy.frexp` bit-for-bit across `float16`,
  `bfloat16`, `float32`, and `float64` (including subnormals) on all backends.
- `substrax.testing.accuracy`: documented the CUDA `float32` division rounding model under XLA
  (PTX `div.full.f32`, maximum 2 ULP -> `4 u` relative bound, pinned to `openxla/xla@97b8433b3ed8`
  and `llvm/llvm-project@c03c4571b1b0` for `jax-v0.12.1`) and added
  `division_roundoff(dtype, *, backend=None)` supporting verified `'cpu'` and `'cuda'` backends
  for real floating-point dtypes, rejecting complex/non-floating dtypes with `TypeError` and
  unverified backends with `ValueError` (#172).
- `substrax.math`: added `masked_mean(values, mask=None, *, axis=None, keepdims=False)` with
  `as_bool_mask` broadcasting (matching `numpy.mean(..., where=...)`), masked non-finite
  isolation, at-least-`float32` accumulation matching `jax.numpy.mean` so `float16` and
  `bfloat16` counts do not overflow, and `safe_divide` zero-denominator value and gradient
  semantics (#171).
- `substrax.control_flow`: exported `error_if` and `branched_error_if` from the package root,
  broadcast `index` to `pred`'s shape in `branched_error_if` so non-scalar predicates preserve
  caller messages eagerly and under `jax.jit`, and documented CPU/GPU/TPU runtime check behavior
  in `docs/api/control_flow.md` (#173).

### Changed

- `substrax.math`: wrapped `safe_root` (general order, keeping `order` traced and static
  `order == 2` dispatch outside), `safe_norm`, `scaled_norm`, `pow2_divisor`, and `frexp`
  computation bodies in `jax.jit(inline=True)` (with `axis`/`keepdims` static, normalizing
  sequence `axis` to `tuple`, and sharing one `_real_or_integer` guard across `pow2_divisor`
  and `frexp`) so eager calls dispatch a single fused kernel while traced calls inline
  identically (#160).
- `substrax.math.pow2_divisor`: clarified in the docstring that on flush-to-zero /
  denormals-are-zero backends (such as XLA CPU) floating-point division of a subnormal input
  flushes `x / pow2_divisor(x)` to `0.0`, while exact round-trip holds on normal inputs
  `|x| >= finfo(dtype).tiny`.
- `substrax.testing.accuracy.mixed_condition_number`: replaced dense `jax.jacrev` host Jacobian
  materialization with per-row XLA `substrax.math.frexp`-scaled pullback reductions via `jax.vjp`
  and `substrax.jacobians.chunks.map_in_chunks` (preserving subnormal input and Jacobian
  sensitivity on every backend), adding an optional keyword-only `batch_size` parameter to cap
  device-side block memory on large outputs (#165).
- `substrax.devices.placement`: removed redundant private `_validate_memory_kind` helper and
  validated `memory_kind` directly via an upfront replicated `NamedSharding` constructor in
  `offload_to_memory_kind` (#166).
- `substrax.testing.nnx_conformance` and `substrax.testing.accuracy`: tightened
  `_require_same_state_leaf` in `check_builds_under_transform` from
  `DEPTH * eps * max(1.0, max|expected|)` to exact `jnp.array_equal` fast-path plus a scale-free
  normwise rounding bound `THRESHOLD * unit_roundoff(dtype) * max|expected|` (no `1.0` floor) so
  small-scale wrong-key and zero-leaf mismatches fail at any scale while accepting the
  eager-vs-XLA rounding difference measured on CPU and GPU initializers (at most
  `13.1 u max|e|`), and extended `unit_roundoff` to accept complex floating dtypes using the
  component unit roundoff (#162).

### Breaking

- `substrax.validation`: consolidated internal integer validators across the package onto
  `validate_positive_int(value, name)` and `validate_non_negative_int(value, name)` (both with
  required `name`), removing the duplicate `substrax.control_flow.loop.validate_positive_int`,
  `substrax.spmd.data_parallel._require_positive_int`, `substrax.runtime.config._check_int`, and
  `substrax.checkpoint.store._check_max_to_keep` helpers (#180). The following public APIs now
  follow the PEP 357 `operator.index` contract (accepting integer-like scalars such as `np.int64`
  as plain Python `int`, refusing `bool`, floats, non-scalar arrays, and tracers):
  - `segmented_remat_scan`, `create_nnx_stack`, and `scan_nnx_stack`: raise `TypeError`
    (previously `ValueError`) for `bool` and non-integer `count`, `length`, or `num_segments`.
  - `split_batch_evenly`: raises `TypeError` (previously `ValueError`) for `bool` and non-integer
    `global_batch_size` or `shards`, and accepts PEP 357 integer scalars (previously `ValueError`).
  - `JaxRuntime`: accepts PEP 357 integer scalars for `cpu_devices` (previously `TypeError`) and
    coerces to plain `int`.
  - `OrbaxCheckpointStore`: raises `TypeError` for `bool` (previously `ValueError`) and
    non-integer `max_to_keep` (previously accepted floats), and coerces PEP 357 integer scalars
    to plain `int`.
  - `OrbaxCheckpointStore.save` and `OrbaxCheckpointStore.save_async`: raise `TypeError` for
    `bool` (previously `ValueError`) and non-integer `step` (previously accepted floats), and
    coerce PEP 357 integer scalars to plain `int`.
  - `struct_from_spec` and `struct_tree_from_specs`: raise `TypeError` (previously `ValueError`)
    for `bool` and non-integer shape entries, and accept PEP 357 integer scalars.
  - `while_loop` (all `kind` values), `bounded_while_loop`, and `checkpointed_while_loop`:
    validate `max_steps` (`>= 0`), `checkpoints` (`>= 1`), and `base` (`>= 2`) via
    `substrax.validation` and pass plain Python `int`s internally. `bool` and non-integer values
    now raise `TypeError` (previously `ValueError` for `max_steps` on `lax`/`checkpointed`,
    accepted `True`/`False` for `bounded` `max_steps`, accepted non-integers for `checkpoints`,
    or raised `ZeroDivisionError`/`RecursionError` for `base`); negative `max_steps` now raises
    `ValueError` across all kinds (previously ran 0 steps on `lax` or raised a math domain error
    on `checkpointed`); `base < 2` raises `ValueError` (previously `ZeroDivisionError` or math
    domain error); PEP 357 integer scalars are accepted and coerced to plain `int`.
  - `OptimizerConfig`: accepts PEP 357 integer scalars for `max_consecutive_nonfinite`
    (previously `TypeError`) and coerces to plain `int`, keeping the signed `int32` upper bound.
  - `@pytest.mark.devices`: accepts PEP 357 integer scalars for `count` (previously
    `pytest.UsageError`), converting `TypeError` and `ValueError` to `pytest.UsageError`.
  - `materialize_linear_map` and `block_jacobian` (`check_batch_size`): raise `TypeError`
    (previously `ValueError`) for `bool` and non-integer `batch_size` or `size`, and accept
    PEP 357 integer scalars (previously `ValueError`).
- `substrax.checkpoint`: completed checkpoint steps are now strictly immutable. Removed the
  `overwrite` keyword argument from `CheckpointStore` and `OrbaxCheckpointStore` (`save` and
  `save_async`) to eliminate data loss when a replacement write fails after deleting the
  existing step (#163). Writing to an already-committed step always raises
  `CheckpointNotWrittenError(..., reason="exists")` before mutating storage; callers should
  write a strictly newer step or explicitly call `delete(step)` first.

## [0.1.53] - 2026-12-22

### Fixed

- `substrax.math.safe_root`: check the order-2 fast path before eager `_as_floating(x)` dispatch so
  square roots enter the `@jax.jit(inline=True)` `safe_sqrt` kernel directly without extra eager
  Python JAX calls.

## [0.1.52] - 2026-12-22

### Added

- `substrax.testing.nnx_conformance` and `substrax.testing.conformance_registry`: added
  `builds_under_transform` (`check_builds_under_transform`) verifying construction under
  `nnx.eval_shape` and `nnx.jit` matches eager state; added co-located `ExpectedFailure` and
  `CaseExpectations` metadata (validated GitHub issue references, non-empty reasons, and optional
  `ConformanceError` message `match` regexes enforced via `pytest.RaisesExc`) on `Case`, plus
  `build_conformance_params`, `assert_conformance_registry_valid` (bidirectional `module_classes`
  completeness, AST detection of nested `nnx.Module` subclasses and non-package directories lacking
  `__init__.py`, and optional live `nnx.BatchNorm` claim checks), `discover_ast_coverage_gaps`,
  `conformance_inventory`, and `check_conformance_ratchet` for conflict-free monotonic CI ratchets.

### Fixed

- `substrax.math`: fixed `scaled_norm` and `safe_norm` on `complex64`/`complex128` inputs to
  compute exact real `|z|` norms (with zero gradient at `0` and radix-2 overflow/underflow
  rescaling under `jax.numpy_dtype_promotion("strict")`, `jax.debug_nans(True)`, and
  `jax.debug_infs(True)`), and fixed integer promotion in `_as_floating`, `safe_sqrt`, and
  `safe_root` under `strict` promotion.
- `substrax.control_flow` and `substrax.solver`: guarded `jnp.result_type` calls in `_maybe_set`
  and `combine_statuses` for `jax.numpy_dtype_promotion("strict")` compatibility.
- `substrax.testing.gradients`: refreshed default-dtype `nnx.Embed.dtype` to `float64` on cloned
  modules during `check_parameter_gradients` and `check_input_gradients` without mutating caller
  modules or explicit lower-precision overrides.
- `pyproject.toml` and `tests/spmd/test_nnx_state_sharding.py`: enabled `xfail_strict = true` in
  pytest configuration and passed explicit `axis_types=(AxisType.Auto,)` to `jax.make_mesh`.
- `uv.lock`: upgraded transitive `sqlparse` to `0.6.1` to resolve `CVE-2026-112307`.

## [0.1.51] - 2026-12-22

### Added

- `substrax.math`: added strict-promotion dtype helpers (`promote_dtype`, `promote_dtypes`,
  `working_float_dtype`) and masked non-finite sanitization (`as_bool_mask`,
  `sanitize_masked_nonfinite`) built strictly on JAX for use under
  `jax.numpy_dtype_promotion("strict")`, `jax.numpy_rank_promotion("raise")`, and
  `jax.debug_nans(True)`.
- `substrax.control_flow`: added `create_nnx_stack` and `scan_nnx_stack` for vectorized
  homogeneous Flax NNX layer stack construction and single-compile cached `lax.scan` execution
  with `RematConfig` and full Graph Mode / Tree Mode (`graph=False`) compatibility.

## [0.1.50] - 2026-12-21

### Changed

- `substrax.checkpoint`: read finalized `metadata` and `dtypes` JSON sidecar files directly
  from disk (falling back to `Checkpointer.load_checkpointables` when a sidecar uses another
  filename), eliminating two redundant Orbax V1 load round-trips on every `restore()` and
  avoiding Orbax load dispatch during `read_metadata()` and `best_step()`.

### Fixed

- `substrax.devices.placement`: handle `RuntimeError` / empty device lists gracefully in
  `supports_pinned_host()`, and inspect `mesh.local_devices[0]` (instead of `mesh.devices.flat[0]`)
  in `_validate_memory_kind()` for multi-host SPMD safety.

## [0.1.49] - 2026-12-21

### Fixed

- `substrax.control_flow`: tag each scan step's input `carry` (rather than output `next_carry`)
  with `jax.ad_checkpoint.checkpoint_name` inside `_wrap_scan_step` so name-based rematerialization
  offload policies (such as `save_and_offload_only_these_names` / `build_remat_offload_policy`)
  emit host offload transfers in the backward jaxpr.

## [0.1.48] - 2026-12-21

### Added

- `substrax.devices`: added `supports_pinned_host`, `build_remat_offload_policy`,
  `offload_to_memory_kind`, `RematOffloadMode`, and `RematPolicy` for generic `pinned_host`
  activation offloading and sharding-preserving memory-kind placement with automatic CPU fallback.
- `substrax.spmd`: added `split_batch_evenly` for strict shard-divisible global batch sizing.
- `substrax.checkpoint`: added zero-allocation `ShapeDtypeStruct` template helpers
  (`array_spec_json`, `to_shape_dtype_struct`, `struct_from_spec`, `struct_tree_from_specs`,
  `StructSpecTree`) for topology-independent Orbax V1 checkpoint restoration.
- `substrax.control_flow`: added `segmented_remat_scan` for two-level `jax.remat` segmented
  `lax.scan` with masked padding for arbitrary non-divisible step counts.

### Changed

- `.github/workflows/python-gates.yml`, `.github/workflows/{ci,codspeed,examples}.yml`,
  `pyproject.toml`: bump the pinned `uv` version to `0.13.4`, default `locked-wheel-deps` to
  `true` using strict lockfile constraints (`uv pip install -c`), add a weekly non-blocking
  `upstream-compat.yml` canary (`--exclude-newer false`), and configure `[tool.uv]`
  `required-version = ">=0.13.4"` with a 7-day external `exclude-newer` cooldown.
- `.github/workflows/python-gates.yml`: run `test`, `shards`, `build`, and `docs` in parallel
  with `lint`, switch `security`, `coverage`, and `docs` to `ubuntu-slim` (`slim-os` input),
  run `security` and `coverage` via isolated `uvx` without syncing the full project environment,
  enforce single-shard coverage and `diff-cover` inline inside `test`, add a `lookup-only`
  pre-commit cache probe in `lint` for already-tested merges, and add explicit `has-docs` and
  opt-in `jax-cache` (`JAX_COMPILATION_CACHE_DIR`) inputs.

## [0.1.47] - 2026-12-20

### Added

- `substrax.checkpoint`: native `best=(metric, mode)` preservation on `OrbaxCheckpointStore`
  (composing Orbax V1 `LatestN` and `BestN` via `AnyPreservationPolicy` with finite-metric
  validation, newest-tie preservation, and unscored-step isolation), asynchronous persistence via
  `save_async` and `wait_until_finished` on `CheckpointStore` and `OrbaxCheckpointStore`, and the
  `BestMode` public export.
- `substrax.optim.NEVER_APPLY_NON_FINITE` and `OptimizerConfig.max_consecutive_nonfinite`:
  opt-in `optax.apply_if_finite` wrapping inside `create_optimizer` (default `None` to preserve
  unwrapped optimizer state trees and existing checkpoints, while allowing callers to skip
  non-finite updates up to a positive limit or indefinitely with `NEVER_APPLY_NON_FINITE`).
- `substrax.spmd.replicate_module_on_mesh`: replicates both `nnx.Variable` leaves and plain
  `jax.Array` buffers of a Flax NNX module or optimizer onto a device mesh via `jax.device_put`
  without prefix filters.
- `substrax.control_flow.RematConfig` and `scan(..., remat=...)`: optional per-step
  `jax.checkpoint` rematerialization policy and `jax.ad_checkpoint.checkpoint_name` carry tagging
  for both `"lax"` and `"checkpointed"` scan lowerings.
- `substrax.math.safe_log`: exact-primal, `NaN`-preserving natural logarithm with zero first- and
  second-order derivatives at `+/-0.0` (customizable `fill_value`, strict dtype promotion, and
  `jax.debug_nans(True)` safe on non-negative inputs).
- `substrax.testing.gradients`: optional `eps` finite-difference step override on
  `check_parameter_gradients` and `check_input_gradients` (defaulting to `1e-6` along the unit
  direction) and `wrt` NNX state filter on `check_parameter_gradients` (defaulting to `nnx.Param`).
- `substrax.solver.nan_when_false`: returns `value` where `condition` holds and `NaN` elsewhere
  without materializing an eager `NaN` constant on the masked branch, preserving strict dtype
  promotion and `jax.debug_nans(True)` compatibility when `condition` is all `True`.
- `substrax.solver.select_converged_or_fallback`: `@jax.custom_jvp` fallback selector that
  linearizes `solve_fn` once and masks input tangents by `is_converged`, giving exact fallback
  derivatives without `0 * NaN` cotangent leakage into shared parameters across `jax.vmap`.

### Breaking

- `substrax.checkpoint.OrbaxCheckpointStore`: migrated from Orbax V0 (`CheckpointManager`,
  `PyTreeSave`/`JsonSave`, and the legacy single-`tree` item wrapper) to Orbax V1
  (`orbax.checkpoint.v1.training.Checkpointer`, direct checkpointables, and `JsonHandler` for
  `metadata` and `dtypes`), removing the direct `etils[epath]` runtime dependency.
- Requires `jax>=0.12.1`, `jaxlib>=0.12.1` (`jax[cuda12]>=0.12.1`), `optax>=0.2.9`, and
  `orbax-checkpoint>=0.12.13` (first release providing Orbax V1 `orbax.checkpoint.v1` with
  `Checkpointer.delete` and `active_processes`). The `checkpoint-orbax-floor` CI job tracks
  `orbax-checkpoint==0.12.13`.

### Changed

- `substrax.spmd.spmd_train_step`: differentiate explicitly over `optimizer.wrt` via `nnx.split`
  and `jax.value_and_grad` without prefix filters so the training step runs identically in Flax
  NNX graph mode and tree mode, honors custom parameter filters, and preserves mutations to
  non-differentiated state such as `nnx.BatchStat`.

### Fixed

- `substrax.solver.guard_unconverged_tangents` and `substrax.solver.guard_nonfinite_tangents`:
  avoid materializing an eager `NaN` constant in `_scale_tangents_by_flag` so valid finite solves
  pass under `jax.debug_nans(True)` and `jax.numpy_dtype_promotion("strict")` across real and
  complex floating dtypes.

## [0.1.46] - 2026-12-19

### Added

- `substrax.solver.guard_nonfinite_tangents`: single-argument `@jax.custom_jvp` tangent guard
  whose primal body is a strictly linear identity and whose `defjvp` rule poisons first- and
  higher-order derivatives to `NaN` whenever any primal entry is non-finite, enabling linear
  tangent solvers inside `jax.lax.custom_root` to transpose cleanly under JAX 0.12+ deferred
  reverse-mode differentiation while preserving refused-primal derivative poisoning.

### Breaking

- Requires `flax>=0.12.10`, the first release that imports on jax 0.11.2 and later. flax 0.12.9
  subclasses `jax.experimental.hijax.HiPrimitive`, which jax 0.11.2 removed.

### Changed

- `jax`, `jaxlib` and `jax[cuda12]` have no upper bound; they were capped below 0.11.2. The lock
  moves jax from 0.11.1 to 0.12.1 and flax from 0.12.9 to 0.12.12.
- `DevicePlacement.place_on_device` builds its sharding with `jax.sharding.make_single_device_sharding`;
  jax 0.12.1 deprecates `jax.sharding.SingleDeviceSharding`.

### Fixed

- `tests/ci/test_flax_jax_pair.py` runs a flax Variable on the resolved jax and checks the declared
  ranges. The test it replaces looked for the text `HiPrimitive` in flax's source, which
  `VJPHiPrimitive` in flax 0.12.10 and later also contains, so it never reported that the cap could
  go.

- `.github/workflows/python-gates.yml`: parse `PYTEST_ARGS` with Python `shlex.split` in the `test`
  and `shards` jobs so quoted expressions (such as `-m "not integration"`) stay intact without shell
  word-splitting, globbing, or Bash 4+ builtins, and update the `audit-lock` action pin to
  `7e4073fad0d00b5db71aae2d39a81c83f8e80727`.
- `.github/actions/audit-lock/audit_lock.py`: forward `--timeout` (default `30`s, up from
  `pip-audit`'s `15`s default) and retry transient missing-report service errors (`ReadTimeoutError`
  / HTTP 5xx) up to 3 attempts with bounded exponential backoff (`2`s, `4`s) while preserving
  immediate failure on reported advisories and non-service errors.

## [0.1.45] - 2026-12-09

### Added

- `substrax.solver`: traced solver outcome taxonomy and implicit-differentiation tangent guard with
  zero runtime dependencies beyond JAX and NumPy (`Status`, `is_successful`, `combine_statuses`,
  `message`, `guard_unconverged_tangents`), giving iterative, root, optimal-transport, and linear
  solvers across stack packages one integer status contract that travels across `jax.jit` and
  `jax.vmap` without per-outcome recompilation (refusing boolean or non-integer status inputs with
  `TypeError` without narrowing 64-bit integers, enforcing a scalar boolean `is_converged` flag on
  `guard_unconverged_tangents`, and poisoning first- and higher-order derivatives on unconverged
  lanes). Consuming solver sites across `opifex` (deleting its local `opifex.core.solver.status`
  and `guard_unconverged_tangents` definitions with zero re-exports across 33 Python files and 4
  docs pages), `cellifex`, `seismifex`, and `calibrax` (`sinkhorn_plan`) adopt `substrax.solver` in
  the same release wave (`receptifex`'s domain-specific 3-code `_median_polish` plate-Diagnostic
  enum remains local).
- `substrax.math.pow2_divisor(x)`: public exact normal power-of-two rescaling divisor
  `clip(2**floor(log2(|x|)), finfo.tiny, 1 / finfo.tiny)` for real floating-point and integer inputs
  (refusing complex and boolean dtypes with `TypeError`), with `jax.lax.stop_gradient`, `1.0`
  fallback on zero or non-finite magnitudes, and integer-bitspace subnormal/finiteness
  classification (preserving eager-vs-`jit` parity under XLA CPU DAZ/FTZ worker pools), allowing
  callers that evaluate homogeneous norms or pairwise differences to divide (`x / d`) or multiply by
  the normal reciprocal (`x * (1 / d)`) and scale back without mantissa rounding error or
  intermediate overflow/underflow on normal inputs.
- `substrax.testing.accuracy.mixed_condition_number(fn, *inputs)`: Gohberg and Koltracht's (1993)
  per-leaf infinity-norm mixed condition number `max(1, ‖|J_l(x)| |x|‖_∞ / ‖f_l(x)‖_∞)`, returning
  a `float` for a single-array output or a matching pytree of `float` values for a container output,
  evaluated via `jax.jacrev` and a dense `(y.size, x.size)` `float64` Jacobian in scoped `float64`
  across every floating-point leaf of `*inputs` (refusing outputs downcast below `float64` with
  `TypeError`, and refusing non-finite inputs, values, or reverse-mode Jacobians, all-zero output
  trees, or zero-by-cancellation output leaves with `‖|J_l(x)| |x|‖_∞ > 0` with `ValueError`, while
  assigning `1.0` to an all-zero output leaf beside non-zero leaves when `‖|J_l(x)| |x|‖_∞ == 0`),
  pairing directly with per-leaf `forward_error_ratio` and `assert_forward_error` without input- or
  output-scale inflation or dilution.

### Fixed

- `substrax.math.scaled_norm` and `substrax.math.pow2_divisor`: capped the divisor's top binade
  `[2**max_exp, finfo.max]` at `1 / finfo.tiny` (`2**(max_exp - 1)`) so its reciprocal `1 / d`
  remains a normal IEEE-754 number when evaluating `x * (1 / d)` or when XLA rewrites broadcast
  division `x / d[..., None]` into `x * (1 / d)[..., None]` under CPU flush-to-zero
  (`scaled_norm(..., axis=1)` on `[2e38, 1e38, 1e38]` previously flushed `1 / 2**127` to `0.0`).
- **Breaking:** `substrax.testing.accuracy.forward_error_ratio` and `assert_forward_error` now
  adapt Reference-LAPACK `dget04` (`TESTING/LIN/dget04.f`, lines 147-172) from multiple
  right-hand-side columns to pytree leaves, computing `max_l ‖x_l - x_ref_l‖_∞ / (κ_l ‖x_ref_l‖_∞ u_l)`
  rather than a flattened 1-norm sum ratio: each pytree leaf (regardless of array rank, including
  2-D matrices without splitting 2-D columns) is scored as one infinity-norm vector block using its
  own `unit_roundoff` and scalar or matching-pytree `condition`; result and reference must share
  identical pytree container structure (`x_treedef == ref_treedef`, refusing `list` vs `tuple` or
  key mismatches with `ValueError`) and per-leaf shapes (refusing `(3, 1)` vs `(3,)` with
  `ValueError`); and an all-zero reference leaf beside non-zero leaves contributes `0.0` when the
  result leaf is identically zero and `1 / u_l` otherwise (`dget04.f`, lines 162-166), raising
  `ValueError` only when every reference leaf is zero. Measured blast radius across sibling
  repositories declaring `substrax` on `origin/main` (and active pull-request branches where counts
  differ): `potenfex` (`origin/main@7d51f8fa`: 63 forward calls, 39/39 tests pass, 0 shape/zero-leaf
  refusals), `opifex` (`origin/main@914e4d82`: 52 forward calls;
  `fix/multiscale-fno-and-continuity-loss@4fe5017d`: 57 forward calls; 0 norm verdict changes, while
  83 1-norm `dget04` test comments require updating in the same release wave), `DiffChem`
  (`origin/main@c4aa82c3`: 50 forward calls, 116/116 pass, 0 shape/zero-leaf refusals), `cellifex`
  (`origin/main@4bd76953`: 44 forward, 2 backward calls, 125/125 pass), `calibrax`
  (`origin/main@313bfaac`: 17 forward calls, 24/24 pass;
  `fix/forecast-scores-x64-crps-and-sanitization@011524ee`: 44 forward calls, 45/45 pass with local
  1-norm `_mixed_kappa_64` moving to `mixed_condition_number`; `feat/sinkhorn-plan@5dacb1bf`: 38
  forward calls, where 1 row-marginal assertion in
  `test_float32_gradient_is_invariant_to_loss_scale_and_unequal_masses_converge` shifts from `13.2`
  to `38.75` and local 1-norm `_plan_mixed_kappa_64` moves to `mixed_condition_number`),
  `fluctifex` (`origin/main@6a16fa5c`: 16 forward calls, 54/54 pass), `artifex`
  (`origin/main@11a813a6`: 11 forward, 5 ULP calls; `feat/diffusion-flow-and-grpo-seams@e8d2a90a`:
  30 forward, 5 ULP calls, 126/126 pass), `datarax` (`origin/main@1d8d0587`: 8 forward calls, 32/32
  pass), and `DiffAV` (`origin/main@f55fdc10`: 0 calls;
  `feat/ad-engine-remediation-and-decoupling@047a2b73`: 1 forward call); `DiffBio@f181dd57`,
  `curifex@5ab2541d`, `receptifex@05309203`, `seismifex@c2188c61`, and `zymifex@d761b936` have 0
  call sites.
- **Breaking:** `substrax.testing.accuracy`: `assert_forward_error` and `assert_backward_error` now
  reject non-finite error ratios (`not ratio < threshold`), distinguishing non-finite computed
  results (`nan`) from finite `float64` ratio overflow (`inf`) without emitting `ldexp` overflow
  warnings; `backward_error_ratio` and `forward_error_ratio` return `nan` on non-finite `x` or
  `apply_a(x)` (exposing a previously silent `NaN` Jacobian at a dual-degenerate LP kink in `opifex`
  `origin/main@914e4d82` `tests/solvers/test_qp.py::test_near_bound_interior_and_degenerate_lp_polish_and_ad`,
  updated in the same release wave) and decompose `norm_a`, `condition`, reference norms, and
  `unit_roundoff` via `math.frexp` so operator and operand scales from `1e-300` up to `1e308`
  neither underflow nor overflow intermediate products; leaf validation enforces floating-point
  dtypes on every leaf (refusing mixed int/bool + float pytrees with `TypeError`) and refuses
  non-finite references, right-hand sides, `condition`, and `norm_a` with `ValueError`; and
  `assert_ulp_against_reference` refuses `NaN` references with `ValueError` and `NaN` results with
  `AssertionError` while accepting IEEE-754 overflow-to-infinity and equal infinities at `0` ULP.

## [0.1.44] - 2026-12-03

### Added

- `substrax.math`: singularity-safe, `NaN`-preserving, second-order-differentiable elementary
  JAX math primitives with zero runtime dependencies beyond JAX (`safe_sqrt`, `safe_root`,
  `safe_norm`, `scaled_norm`, `safe_hypot`, `floor_at`, `safe_asinh`, `safe_divide`,
  `safe_arccos`, `safe_arcsin`, `safe_atan2`), combining hardware-`sqrt` single-op Euclidean
  norms, `hyperbolix`-referenced exact power-of-two rescaling, zero-bias double-`where` safe
  division, and `@jax.custom_jvp` inverse trigonometric guards.
- `substrax.compute.serving` and `substrax.compute.skypilot_serving`: provider-neutral
  `ServingSpec` (`SERVING_SPEC_VERSION = 1`, `UNKNOWN_FIELDS_REFUSED`, optional
  `runtime: JaxRuntime | None = None` for non-JAX servers), `ReadinessProbe`, `ReplicaPolicy`,
  `EndpointState`, `EndpointHandle`, `EndpointStore`, `ServingBackend` protocol, and
  `SkyPilotServingBackend` delegating to SkyPilot's native `sky.serve` controller through the
  isolated `substrax.compute.sky_sdk` interpreter bridge (`serve-up` with exclusive `"x"` +
  `fsync` request receipt, `serve-status`, `serve-down`) without importing JAX or SkyPilot at
  import time.
- `.github/actions/check-release`: reusable composite action verifying that CI-built wheel and
  sdist distributions in `dist-dir` hold no stray visible files, agree on a single package
  `Version`, match `run-ref` (`refs/tags/v<version>`), and match `version-tag` when `target`
  equals `require-version-tag-for`. `publish.yml` delegates its `check-release` step to this
  action so stack repositories share one tested implementation.
- `python-gates.yml`: optional `git-token` secret for fetching private GitHub dependencies in
  `uv.lock` via `gh auth setup-git`, scoped strictly to dependency installation steps so
  downstream test, lint, and import steps never inherit the token.
- `python-gates.yml`: `locked-wheel-deps` boolean input (default `false`). When true, the
  build job installs the built wheel alongside the exported non-dev lockfile dependencies so
  repositories whose runtime dependencies use `[tool.uv.sources]` still validate wheel metadata
  and isolated imports in a clean environment.

### Security

- `publish.yml` pins `pypa/gh-action-pypi-publish` at v1.14.3 (`7245906f`) in both publish jobs,
  where it pinned v1.14.2. GHSA-5xjx-3w67-w9x9 covers 1.14.2 and earlier: a certificate
  authority in the chain Sigstore uses for PyPI Trusted Publishing and attestations was revoked.

## [0.1.43] - 2026-12-02

### Added

- `substrax.jacobians`: `block_jacobian(residual_fn, params, blocks, *, mode, batch_size)`
  returns one Jacobian per block of a residual defined per block (a point, a factor, a cost
  term), by reverse mode when a block has fewer residuals than parameters and forward mode
  otherwise. `materialize_linear_map(linear_fn, size, dtype, *, batch_size)` returns the matrix
  of a linear map such as `jax.linearize`'s. Both compute `batch_size` blocks or columns at a
  time with each chunk rematerialized, so neither the build nor a reverse pass through it holds
  more than one chunk's inner values. Forward mode over every basis vector of a residual with
  nested derivatives carries all of its inner values in each pass. Ported from jaxls's
  per-cost Jacobians.
- `python-gates.yml`: inputs `apt-packages` and `brew-packages`, lists of system packages the
  test job installs before the tests, on a Linux and on a macOS runner. A suite may drive a
  system tool the runner image lacks: macOS ships bash 3.2, and utilifex's tests of scripts that
  need bash 4.3 skipped in this job. A word that is not a package name is refused before
  anything is installed.

### Changed

- The commit hook runs the suite with four pytest-xdist workers and prints pytest's header, which
  carries the shuffle seed a failure needs to be repeated. `-q` hid it.

## [0.1.42] - 2026-12-01

### Added

- `python-gates.yml`: the lint job validates `.pre-commit-config.yaml` with
  `pre-commit validate-config` before it runs the hooks. The file is named, since the command
  with no file name validates nothing and exits 0.
- `python-gates.yml`: a `bandit-targets` input, the space-separated paths Bandit scans in its one
  `-ll` run. It defaults to `src/<package>`, so a caller that passes nothing runs the same
  command as before.
- `python-gates.yml`: a `derive-status` input. When true, the lint job runs
  `scripts/derive_status.py --check`; substrax's own `ci.yml` passes it in place of its
  separate `derive-status` job.
- `python-gates.yml`: a `shards` job for a sharded caller. It compares the pytest-split groups
  with the whole collection for the run's seed and fails on a test in two shards, in none, or in
  a shard but not the collection. A `min-collected-tests` input is the fewest ids the collection
  may hold; substrax's `ci.yml` sets it to 2000.

### Changed

- The scheduled dependency audit in `ci.yml` runs every day at 00:00 UTC, where it ran on
  Mondays.

### Fixed

- `substrax.testing.gradients`: `check_parameter_gradients` and `check_input_gradients` return a
  gradient computed in a mode they checked. With `modes=("fwd",)` it is `jax.jacfwd`'s, so a loss
  JAX differentiates in forward mode only, such as one through `lax.while_loop`, is checked and
  returned; before, the return value was always `jax.grad`'s and raised for such a loss.

## [0.1.41] - 2026-11-30

### Added

- `substrax.control_flow`: loops whose number of steps depends on the data, differentiable under
  `jax.jit` and `jax.vmap`, ported from `patrick-kidger/equinox` at `b112222` (Apache-2.0).
  `while_loop(cond_fun, body_fun, init_val, *, max_steps, buffers, kind, checkpoints, base)`
  lowers to `kind="lax"` (`lax.while_loop`, forward mode only), `kind="checkpointed"` (reverse
  mode with `checkpoints` copies of the carry, by online treeverse after Stumm and Walther 2010
  and Wang and Moin 2009) or `kind="bounded"` (nested `lax.scan`s up to `max_steps`, both modes).
  `scan` runs `lax.scan` or the checkpointed loop. `buffers` marks arrays written once per
  location, read as `buf[i]` and written as `buf.at[i].set(x, pred=...)` in place;
  `buffer_at_set` performs the same write on a plain array. `unvmap_any`, `unvmap_all` and
  `unvmap_max` also reduce over batch dimensions. `nondifferentiable`,
  `nondifferentiable_backward`, `nonbatchable` and `nontraceable` are identities that raise under
  the transform they name.
- `substrax.testing.waiting.wait_until(condition, seconds=..., what=...)`, the one deadline loop
  for a test that waits for a file, a log line or a process: it returns once the condition
  holds and raises `TimeoutError` naming what was awaited. The delays are those of CPython's
  `test.support.sleeping_retry` (10 ms, doubling to 1 s). Seven hand-written loops in this
  repository use it, two of them in `substrax.testing.compute`.
- A ban on reading a clock in tests, as ruff's `banned-api` (TID251) scoped to `tests/`:
  `time.perf_counter`, `time.time`, `time.monotonic`, `time.process_time`, their `_ns` forms,
  `timeit`, and calibrax's `time_calls` and `compare_calls`. A pass or fail on elapsed time, or
  on a ratio of two timings, measures the machine as well as the code. A read that belongs in a
  test carries `# noqa: TID251` and its reason. `docs/api/testing.md` gives the table for other
  repositories to carry.
- A reusable `codspeed.yml` workflow: a stack repository's benchmarks timed in walltime mode on
  CodSpeed's bare-metal runner and compared with the base commit, with the token and OIDC
  uploads, the fork guard, and a run of the benchmarks as tests when no credentials are set. A
  caller names its benchmark target, pins the workflow by commit and grants `id-token: write`.
  calibrax and artifex each carry a copy of these steps today.

### Changed

- This repository's tests read no clock (18 reads before). The early-stopping callback's cost
  is asserted by counting function starts per epoch, at two history lengths, where a ratio of
  two timings was; `CallbackList` dispatch is counted the same way (one start for the list's
  method and one per callback); three bounds that only stopped a hang (two runs that never end,
  a quadratic scan) are `pytest.mark.timeout`.
- `forward_error_ratio`'s docstring says when a computed condition number may be clamped to 1:
  only when it fell short of 1 by rounding, since a larger shortfall is an error in computing it.

## [0.1.40] - 2026-11-28

### Added

- `substrax.testing.accuracy`: accuracy assertions whose bound is the dtype's unit roundoff `u`
  scaled by the problem, never by the tested method's tolerances, steps or operation counts.
  `backward_error_ratio` and `forward_error_ratio` are LAPACK's `dget02` and `dget04` test
  ratios, `‖b − A x‖₁ / (‖A‖₁ ‖x‖₁ u)` and `‖x − x_ref‖₁ / (κ ‖x_ref‖₁ u)`, with
  `assert_backward_error` and `assert_forward_error` comparing them with `THRESHOLD`, LAPACK's
  `THRESH` of 30. `unit_roundoff(dtype)` is half the machine epsilon, as in LAPACK's `dlamch`.
  `assert_ulp_against_reference` counts units in the last place of the result against a wider
  reference, rounding the reference to the result's dtype first: `chex.assert_trees_all_close_ulp`
  alone counts in the common type, so one float32 unit against a float64 reference reads as about
  5e8. The ratios are taken in NumPy, so a float64 reference keeps its precision with jax's x64
  off. `chex` (>= 0.1.90, the first release whose ULP assertion handles bfloat16) is a new
  dependency.

## [0.1.39] - 2026-11-28

### Added

- `substrax.rng.require_key(key, *, name="key")`: the guard a pure function puts on the key it
  takes by keyword. One typed key or one legacy `uint32` key is returned as given; anything
  else raises one `TypeError` that names what was passed and what to pass instead: `None`, an
  integer, an array that is no key, a batch of keys, an `nnx.Rngs` or an `nnx.RngStream`.
  `jax.random` refuses the same arguments in different words and with two exception types
  (`TypeError` for what is not a key, `ValueError` for a batch), and only where the key is
  first used. The guard reads shape and dtype only, so it holds under `jax.jit` and for each
  row of a `jax.vmap`. It is the counterpart of `stream_key`, which guards a method's `rngs`.

## [0.1.38] - 2026-11-27

### Added

- `substrax.rng.stream_key(rngs, stream)`: the next key of one stream of an `nnx.Rngs` given at
  call time, by flax's own lookup (the `default` fallback and the error for a missing stream are
  flax's), refusing anything that is not an `nnx.Rngs` with a `TypeError` that names what it got.
  A method that draws can then report a raw key, an `nnx.RngStream` or `None` passed as `rngs`
  in one way, where each used to fail differently.
- `substrax.rng.DEFAULT_STREAM`, `PARAMS_STREAM`, `DROPOUT_STREAM`, `SAMPLE_STREAM` and
  `STANDARD_STREAMS`: the stack's stream names, defined once.
- `substrax.rng.legacy_key_shape()` and `is_legacy_key(value)`: the shape of a legacy `uint32`
  key under the default PRNG implementation, and the test for data of that shape. `key_from` and
  the conformance checks read this one definition, so both follow `jax_default_prng_impl`.
- `substrax.testing.nnx_conformance.Case.draws` and the `output_follows_key` check: a case whose
  call draws samples owes this check in place of `eval_deterministic`. In `.eval()` and in
  `.train()` different keys must give different outputs and the same key the same output, the
  same-key run starting with every PRNG key the module holds changed. A sampling module could not
  be given a conformance case before, because every case owed a key-independent `.eval()`.

### Changed

- **Breaking:** `substrax.testing.pytest_plugin.RNGS_FIXTURE_STREAMS` is removed; the `rngs`
  fixture builds `substrax.rng.STANDARD_STREAMS`, the same four names.
  `nnx_conformance.STREAMS` is that tuple too.
- `nnx_conformance`'s same-key runs also change a legacy `uint32` key a module holds
  (`substrax.rng.is_legacy_key`), so a draw from one is found as a draw from a typed key already
  was.

## [0.1.37] - 2026-11-24

### Added

- `[tool.substrax.examples] pending`: examples held back until the work they wait on lands, each
  keyed by its path as its page records it and given a reason. `substrax-notebooks check` and the
  `example-conformance` hook print the reason in place of a pending example's findings and do not
  fail on them, the shared example tests skip its guide check and its run with the reason, the run
  never started, and compute's examples jobs leave it out. A pending example that follows the guide
  fails both checks until its entry is removed, so the list only shrinks; a blank reason, or a key
  that is not an example's path or names no example, is refused when the settings are read. A
  repository adopting the guide can now run every example in CI while the examples that show
  defects under repair wait for their fixes, instead of holding back the whole job.

### Changed

- `.python-version` pins 3.12, the oldest Python the package supports, so `./setup.sh` and
  any uv command without `--python` build on it rather than on the newest interpreter
  installed (a free-threaded 3.14 on one development machine).

## [0.1.36] - 2026-11-24

### Fixed

- `testing.nnx_conformance`'s `train_dropout_varies` now finds randomness a call-time key does
  not control when it comes from state the module holds. Its same-key run started from a clone
  of the module, so a draw from a held stream or key repeated exactly: a module that passed its
  call-time `rngs` to one dropout leaf and not another, or added noise from a stream it held,
  passed. The same-key run now starts with every PRNG key the module holds folded once more
  (`nnx.Rngs` streams and raw keys in any Variable), so such a draw changes the output and the
  check fails. A key held as raw `uint32` data cannot be told from other integers and is not
  reached. Each module the tests build to break a check must now fail it with the message of its
  own defect, not merely raise `ConformanceError`: the earlier toy for a held stream failed on
  the different-keys comparison, so the same-key comparison was never exercised.

## [0.1.35] - 2026-11-23

### Fixed

- `testing.nnx_conformance` reports two module defects it used to crash on. `state_structure`
  described every Variable by `jnp.asarray` of its value, so a Variable holding `None` raised
  `ValueError` instead of being described; a Python value is now described by its type, and a
  forward pass that replaces a cached `None` with an `int` fails the check. `jit_matches_eager`,
  `rows_independent` and the gradient checks treated `FlaxError`, `JAXTypeError` and
  `ValueError` as a transform refusing the module, but not the `OverflowError` JAX raises when a
  transform turns a Variable's Python `int` that does not fit the integer dtype into an array;
  that refusal now fails the check as `ConformanceError`. artifex's distributions, which cache a
  Python-int hash of their parameters in `nnx.Cache`, crashed all three checks.
- Every check requires a case's call to return a pytree of arrays, the documented contract of
  `Case.call`, and reports any other leaf as `ConformanceError` naming its path and type. A
  string among the outputs (a metrics dict naming its kind), a host `float` or a dataclass used
  to crash the comparisons, `nnx.jit` or `nnx.vmap` with `TypeError` or `AttributeError`.
- Output comparisons covered only floating leaves, so for a module returning integers (token
  ids, class labels) `eval_deterministic`, `train_dropout_varies`, `jit_matches_eager`,
  `tree_mode_split`, `view_matches_modes` and `rows_independent` compared nothing and passed or
  failed regardless of the module: a token-dropout module whose train calls differ was reported
  as agreeing. Integer and boolean outputs are now compared exactly; the gradient checks still
  differentiate the floating outputs only.
- Output comparisons paired leaves without comparing the pytrees' structure, so outputs whose
  keys differ (a module dropping whole named outputs, as modality dropout does) crashed with
  `ValueError` from `zip` when the leaf counts differed and were reported as agreeing when they
  did not. Outputs of different structure now differ: `train_dropout_varies` counts them as
  varying, and `jit_matches_eager`, `tree_mode_split`, `view_matches_modes` and
  `rows_independent` fail naming both structures.
- A call returning no arrays (a hook returning `None`, an empty dict) made every output
  comparison vacuously true, so every check passed having compared nothing; it now fails each
  check. `rows_independent` crashed with `IndexError` on an output without a leading batch axis
  (a batch summary); it now fails naming the output, since such a case does not claim
  `is_rowwise`.

## [0.1.34] - 2026-11-22

### Added

- `testing.nnx_conformance.Case.rng_streams`: the streams a module takes at call time, as
  `rngs=`. Flax recommends this style for new code (`docs_nnx/guides/randomness.md`), and its
  gemma example builds `nnx.Dropout(rate)` and passes `rngs` on each call. When a case names its
  streams, every check passes an `nnx.Rngs` of them, built from a key the check chooses and the
  same for two computations it compares. `train_dropout_varies` then asks that different keys
  give different outputs and that the same key, from the same starting state, give the same
  output, which finds randomness the key does not control. `eval_deterministic` gives its two
  calls different keys, so an eval output must not depend on the key. A case without
  `rng_streams` is checked as before.

## [0.1.33] - 2026-11-21

### Changed

- **Breaking:** `testing.nnx_rules` replaces `mode-flag-default` with three rules for flax's mode
  contract. `.train()` and `.eval()` set the attributes `deterministic` and
  `use_running_average`, and `nnx.view` calls `set_view`; a mode is correct when those reach it.
  - `mode-override`: a mode flag defaulting to a bool in any function but `__init__`. A
    constructor's bool default is the initial mode, as in `nnx.Dropout(deterministic=False)`, so
    a layer storing it, which `mode-flag-default` reported, is no longer a finding.
  - `unread-mode-flag`: a mode flag the function never reads; a body that only declares an
    interface is spared.
  - `unreachable-mode`: a mode stored under a name `.eval()` does not set (`self.training`,
    `self._deterministic`), or a constructor flag neither stored nor passed on under those names.

  An exemption naming `mode-flag-default` now raises `MalformedExemptionError`; delete it, since
  the site it covered is either no finding or one of the new rules'.

### Added

- `testing.nnx_conformance` check `view_matches_modes`: `nnx.view(module, deterministic=...,
  use_running_average=...)` computes what `.eval()` and `.train()` do and advances the same RNG
  streams. A custom leaf owning its mode without `set_view` keeps its old mode in a view, and a
  module storing an `nnx.Rngs` with a `default` stream has a key drawn by `nnx.view`'s `set_view`
  probe; both fail.
- `testing.nnx_premises`: `eval-sets-only-flax-mode-names` and `view-reaches-only-set-view`.

## [0.1.32] - 2026-11-20

### Fixed

- `testing.gradients.check_parameter_gradients` and `check_input_gradients` take their finite
  differences with a step of 1e-6, PyTorch `gradcheck`'s float64 default, instead of
  `check_grads`' 1e-4. A central difference's truncation error grows as the step squared, and at
  1e-4 it failed correct gradients: `sin(150 p)` at 0 differs by 1.2e-4 relative against the
  1e-5 tolerance, and a parameter 5e-5 from a `leaky_relu` kink differences across it. Both pass
  at 1e-6. In artifex's conformance suite an SE(3) equivariant layer (relative error 1.9e-5 at
  1e-4, converging quadratically) and a StyleGAN3 generator (whose error collapsed by six orders
  once the step fell below the distance to a kink) failed with correct gradients. The float64
  tolerance is unchanged, and a wrong gradient still fails.

## [0.1.31] - 2026-11-19

### Fixed

- `testing.gradients.check_parameter_gradients` and `check_input_gradients` compare the gradient
  with finite differences along one random direction of unit norm, as JAX's
  automatic-differentiation docs and PyTorch's fast `gradcheck` do: `check_grads` differentiates
  `t -> loss(m + t * u)` at `t = 0`. `check_grads` applied to the parameters drew an unnormalised
  direction of norm about `sqrt(n)`, so on a module with thousands of parameters its 1e-4 step
  moved them by about 1e-2 and its truncation error failed a correct gradient: an 8,320-parameter
  two-layer `tanh` module fails before and passes after; a 7,721-parameter UNet showed an error
  falling as the step squared. `check_grads`' step and float64 tolerance are unchanged.
- `testing.nnx_conformance`'s float64 gradient check casts only floating inputs, through the new
  `testing.gradients.as_float64`; an integer label input was cast to float64 and refused by the
  table lookup it indexes.

## [0.1.30] - 2026-11-18

### Fixed

- `testing.nnx_conformance`: a transform refusing a module fails the check with
  `ConformanceError`, as a failed check always did: flax's errors (dropout drawn or statistics
  written in `.eval()`, refused under `jax.grad` as a Variable mutated from another trace
  level), JAX's tracer errors (Python control flow on a traced value under `nnx.jit`) and the
  `ValueError` of a split or mapping flax cannot do, in `tree_mode_split`, `jit_matches_eager`,
  `rows_independent`, `gradient_finite` and `gradient_matches_finite_differences`. Before, the
  gradient and jit checks let these escape as flax's or JAX's own errors, indistinguishable from
  a defect in the check. The refusal is the error's cause.
- `testing.gradients.check_parameter_gradients` and `check_input_gradients` leave a Variable
  holding a Python value as it is; they raised `AttributeError: 'float' object has no attribute
  'dtype'` on one.
- `RELEASING.md` names the CHANGELOG link update that `tests/ci/test_changelog.py` requires of
  a release: the `[Unreleased]` link compares from the new tag, and the new version has its own
  compare link.

## [0.1.29] - 2026-11-18

### Added

- `substrax.testing.nnx_rules`, source rules for Flax NNX library code, read from the syntax tree
  without importing it:
  - `seed-literal` is the union of the copies DiffBio and datarax carried: `nnx.Rngs(<int>)`,
    `jax.random.key`/`PRNGKey(<int>)`, numpy `default_rng`/`RandomState`/`Philox(<int>)`,
    `np.random.seed(<int>)`, `seed = <int>` and `seed=<int>` defaults and keywords;
  - `rngs-probe`, `rngs-fallback`, `trainable-metadata`, `salted-hash` (calls inside `__hash__`
    are exempt), `mode-flag-default` and `noop-super-init`.

  `findings(root, directories, rules=...)` reports each unexempted site. A site is exempted on its
  line with `# substrax-allow: <rule>: <reason>`; an exemption naming no known rule, or no
  reason, raises `MalformedExemptionError`. It imports the standard library only, held by the
  `.importlinter` contract it shares with `source_scans`.
- `substrax.testing.nnx_premises`: the framework facts those rules and the conformance checks
  rest on, measured on the installed flax, jax and Python. `check_premises()` raises
  `PremiseChangedError` naming each changed premise and the rules resting on it, so a job
  installing the newest releases finds a change before code relying on it misbehaves.
  `graph-mode-is-default` turns false when flax adopts tree mode (FLIP 5310).
- `substrax.testing.nnx_conformance`:
  - `Case` describes how to build and call a module and what it claims.
  - `module_classes(package)` is the denominator of a repository's cases.
  - `CHECKS` holds ten checks: state structure fixed at construction, Variables holding arrays,
    tree-mode split, deterministic and keyless `.eval()`, `.train()` dropout, batch statistics
    moving in training only, `nnx.jit` matching eager with one trace, independent rows under
    `nnx.vmap`, a finite float32 gradient, and a float64 gradient matching finite differences.
  - A failed check raises `ConformanceError`.
  - Comparisons allow `DEPTH * eps(dtype) * scale`, and runs that are compared start from cloned
    state, so one defect fails one check.

## [0.1.28] - 2026-11-17

### Added

- The example guide's Full recipes section: when an example ports a published reference, its
  recipe is the reference's configuration at its published scale, `recipes/<path>.py`, a plain
  script whose constants cite the reference, whose `main()` returns each measured value beside the
  published one, and which calls the same API as its example; it is held to `RECIPE_RULES`, runs as
  a compute job's task when written or changed, and its page is written from that run's record.
  `docs/guides/recipe_template.py` is the template, and the guide's checklist asks a reviewer for
  logic shared through the package rather than copied.
- `substrax.recipes`: a repository's full recipes, `recipes/<path>.py`, each the published-scale
  run of the example `examples/<path>.py` it pairs with by path. `discover_recipes` lists them by
  the rule examples follow (a private part, starting with `_`, is no recipe), `paired_example`
  gives a recipe's example, and `recipe_page_path` its page, `docs/examples/<path>.recipe.md`,
  beside the example's. `corpus_problems` reports a recipe whose example is gone and a recipe page
  whose recipe is gone, and no longer reports a recipe's page as a stray under `docs/examples`.
- Recipes are held to the guide's rules about code. `check_recipe` and `RECIPE_RULES` in
  `substrax.notebooks.conformance` apply `parses`, `main` (a top-level `main()` and a closing
  `__main__` guard), `no-arguments`, `no-backend-forcing`, `no-env-writes`, `artifacts`,
  `no-star-imports`, `typed-keys` and `gpu-check` (a recipe calling `require_gpu()` calls it right
  after its imports) to a recipe read as plain Python. `substrax-notebooks check` takes recipes
  beside examples, the `example-conformance` hook watches `recipes/*.py`, the example tests collect
  `recipes/<path>.py::follows-the-guide`, and `substrax-notebooks test` runs `recipes` by default
  where it exists.
- `substrax.examples.lexical_path`: a path made absolute and normalised as written, without
  following a link, as `example_source` and `substrax-notebooks check` compare paths.
- `substrax-notebooks recipe RECIPE` runs a recipe as its script in a fresh interpreter, so no
  module the runner imported stands in for one of the recipe's (its directory first on
  `sys.path`, its path as `sys.argv[0]`, `__name__` `"__main__"`), and writes what its `main()`
  returned, with the recipe's path, digest (`script_sha256`, the identity a page records), wall
  time, devices and versions, to
  `$AVITAI_OUTPUT_DIR/recipe_record/record.json`: `substrax.notebooks.recipe_run` (`run_recipe`,
  `write_record`, `RecipeRecord`). A recipe without a top-level `__main__` guard calling `main()`,
  whose run exits with a status other than 0, or whose `main()` returns what JSON cannot hold
  leaves no record (`RecipeRunError`).
- A compute job takes `recipes`, directories under `recipes/`, whose recipes become tasks after the
  examples' and before the commands, each running `python -m substrax.notebooks recipe` with the
  task's limit; `substrax.compute.recipe_tasks` makes them. `substrax.recipes.recipe_source` gives
  a recipe's path from the root, and `substrax.examples.source_below` the path of a script below
  either directory, refusing one reached through a symlink.
- `substrax-notebooks recipe-page RECORD...` writes each recipe's page,
  `docs/examples/<path>.recipe.md`, from a record fetched from its run
  (`substrax.notebooks.recipe_pages`): the recipe's one-line summary as the title, the header an
  example's page opens with, a link to the example's page, and what `main()` returned, as a table
  for a flat mapping and as JSON otherwise. A record of another version of the recipe, or a value
  holding a local path, is refused. The recipe rules gain `page` (`check_recipe_page`: a missing,
  stale or edited page), which `RECIPE_SOURCE_RULES`, what `substrax-notebooks check` and the
  commit hook apply, leaves out as `SOURCE_RULES` leaves out an example's.
- `substrax.notebooks.kernel_setup.report` returns a run's report (`Report`: the devices, the
  versions, and `main()`'s value or why JSON cannot hold it), which `write_report` writes, and
  `run_as_script` runs a script as `python` runs it and writes that report with the run's wall time.
  A recipe's record and a page's `Provenance` share `RunOrigin`.

### Changed

- **Breaking:** the `no-backend-forcing` and `no-env-writes` findings name "the script" rather
  than "the example", since they hold over recipes too; the path before each finding says which
  file it is.
- **Breaking:** `substrax.examples.ExamplePathError` is `ScriptPathError`, raised for a path that
  is no example's or recipe's.
- The header that opens a generated page and the record that closes it (the run's origin and the
  sha256 of the page's text, origin and figures) are `substrax.notebooks.page_records`, which an
  example's page and a recipe's page share; a page's record keeps its format.

## [0.1.27] - 2026-11-14

### Added

- `[tool.substrax.examples]` takes `budgets`, examples' own budgets in seconds keyed by each
  example's path as its page records it (`examples/<path>.py`); an example's entry replaces
  `budget_seconds` for its run in `substrax-notebooks page` and in the shared example tests. A key
  in another form or naming no example, or a value that is not a finite number above zero, is
  refused. `check_page` reports `over-budget` when a committed page records a run longer than its
  example's budget, so a budget lowered below a measured run is found without running anything.
  `ExamplesConfig.budget_for` gives an example's budget.
- The shared example tests take `--examples-budget-seconds`, and `substrax-notebooks test`
  `--budget-seconds`: a lane's budget for every example without a `budgets` entry, in place of
  `budget_seconds`; an example's own entry still applies. A value that is not a finite number
  above zero is a usage error.
- `substrax-notebooks page --into-outputs` writes each page and its figures under the run's
  outputs, at their path from the repository root (`$AVITAI_OUTPUT_DIR/page/docs/examples/...`),
  rather than into the repository, so a page made on a remote machine comes back with the run's
  files to be committed; `generate_page` takes `destination` for it.
- `python -m substrax.notebooks` runs `substrax-notebooks` on the running interpreter, as a
  compute task runs it, whatever the remote machine's `PATH` holds.
- `ExampleRun.returned_as(shape)` reads what an example's `main()` returned as a value of
  `shape`, such as a `TypedDict`, validated strictly as `ChildResult.report_as` reads a child's
  report, and `substrax.testing.example_suite.ExampleRunner` is the `example_run` fixture's type,
  so a test of an example's results type-checks: `returned` is a `JsonValue`, which a test could
  not index without a type error.
- `.github/workflows/examples.yml`, a reusable workflow a stack repository calls, pinned by commit
  beside the gates, to run its examples as the guide runs them: on a pull request
  `substrax-notebooks test --changed-since` against the base branch it fetches, on any other event
  every example, on CPU runners, under the uv the gates pin. `python-gates.yml` is unchanged, so
  its callers keep their pins. The guide's pull-request snippet calls it.

### Changed

- One function decides an example's path from the root, `substrax.examples.example_source`
  (raising `substrax.examples.ExamplePathError`), and every tool that names an example asks it:
  the `substrax-notebooks` commands, the shared example tests, the run's provenance, `page_path`,
  the `names` rule, the settings' `page_size_exempt` and `budgets`, the change selection and
  compute's example tasks. So every one refuses an example reached through a symlink below the
  root, as the shared example tests already did; `substrax-notebooks check` and `page` used to
  accept a linked `examples/` directory. A link above the root, such as one filesystem mounted at
  two paths, changes nothing. A compute job's `examples` directory outside `examples/` is refused.
- The corpus check holds `docs/examples` to generated pages and their figures only: any other file
  there, an image, a script or a template as much as a hand-written page, is reported, and the
  message says so and names `docs/examples.md` as the home of an examples overview, where it said
  the page's example was renamed, moved or removed. A notebook under `examples` with no script is
  reported. A hand-written `python examples/...` command is read as `uv run python examples/...`
  is, and a path holding `<`, `>`, `{`, `}` or `*`, a placeholder for a shape, is not a command.
  `substrax.examples.is_private` and `substrax.notebooks.pages.figures_directory` are public.
- **Breaking:** a compute job's example tasks take their examples' budgets from
  `[tool.substrax.examples]` (an example's `budgets` entry, else `budget_seconds`), the budget
  `substrax-notebooks page` and the shared example tests hold them to, so a job listing `examples`
  needs that table. The job key `task_timeout_seconds` is now `command_timeout_seconds` and
  budgets the job's commands only; the old key is refused. `substrax.compute.example_tasks` takes
  `budget`, a function of each example's path, in place of `timeout_seconds`.
- With `--examples-changed-since`, a test of an example's results that changed, or a file under
  `tests/examples` that is no test module (a helper any result test may import), runs the example
  it asks for through `example_run` even when the change left that example's run out, as
  pytest-picked runs a changed test file; an unchanged result test of such an example is still
  skipped.
- **Breaking:** `substrax.notebooks.source` is now `substrax.notebooks.text`: `read_utf8` (was
  `read_source`) raises `NotUtf8Error` (was `ExampleSourceError`), which names the file and the
  byte, and makes every line ending `\n`. Every tool reads a script, notebook or page through it,
  the run included, so a run executes the cells the clean notebook holds even when the script
  opens with a byte order mark. `script_sha256` hashes the script's text as read, so a byte order
  mark or lone carriage returns leave it the same version, and raises `NotUtf8Error` for a script
  that is not UTF-8.

- `substrax-notebooks` takes an example's notebook as naming the script beside it, so `convert`
  writes a notebook again from its script and `check` checks a notebook edited by hand through its
  pair; a script named with its notebook is taken once. A path that is neither a `.py` nor a
  `.ipynb`, and a notebook with no script, are refused (exit 2), where such a path was skipped and
  the command exited 0. The `example-conformance` hook watches `examples/**/*.ipynb` too.
- `substrax-notebooks page` reports a GPU-required example run without a GPU in one line,
  `<script>: GPU-required and no GPU here: <the refusal>`, read from the run's own
  `GPUUnavailableError`, where it printed the run's traceback. The example tests' GPU skip and the
  command share `substrax.notebooks.conformance.no_gpu_reason`.
- **Breaking:** a compute `examples` job runs each example as its clean notebook, one task each,
  on the project's interpreter (`python -m substrax.notebooks`), where it ran `python
  examples/<path>.py`. A job listing `examples` sets `examples_mode`: `"test"` runs
  `substrax-notebooks test` on the example (its run compared with its committed page), `"page"`
  runs `substrax-notebooks page --into-outputs`, so a page made where a GPU is comes back with the
  run's files. The run holds each example to its own budget; the task's limit is
  `command_timeout_seconds`, else the job's `timeout_seconds`, and a limit below an example's
  budget is refused. `substrax.compute.example_tasks` takes `mode` (`substrax.compute.ExampleMode`)
  and `timeout_seconds` in place of `budget`. The project needs `substrax[notebooks,testing]` in
  the extras the job installs.
- The Modal backend's default `ignore` keeps `.git` in the image, which an example job needs:
  each run of an example checks the checkout with git and refuses outside one.
- The guide's test of an example's results annotates `example_run` with `ExampleRunner` and reads
  `main()`'s value with `returned_as`, and lives in `docs/guides/example_result_test.py`, which
  the guide quotes and the repository's ruff and pyright check (pyright's `include` holds
  `docs/guides`, the template included); a test runs it against the template's real run.
- The example template's `main()` cell follows Results, so the page shows the run's output
  there, where it came after Next Steps and the page ended with it; the guide says so, and says
  the last code cell, not the script, ends with the `__main__` guard, as the `main` rule checks.
- The guide leaves every notebook under `examples/` to `convert`: ruff's `extend-exclude` with
  `force-exclude`, since a fix applied to a notebook (measured with `ruff check --fix`) leaves it
  out of step with its script and `extend-exclude` alone does not stop a hook that passes the
  path, and every other hook that writes notebooks excludes them.
- The guide's pull-request command comes with the checkout that fetches `origin/main`
  (`fetch-depth: 0`): `actions/checkout` fetches one commit by default, and the command refuses
  a ref that names no commit.
- The guide says what a Next Steps link is relative to: a link to the repository's docs site is
  relative to the example's page, which `mkdocs build --strict` checks, and one outside the site
  is a full URL.

### Fixed

- `--examples-changed-since=REF` (and `substrax-notebooks test --changed-since`) counts changes
  from `REF`'s merge base with HEAD, as a pull request's diff does, rather than from `REF` itself:
  a file `REF` gained after the branch point no longer counts as changed, so a pull request whose
  base moved on runs only the examples it touched. A `REF` sharing no history with HEAD is a
  usage error.
- An example in a subdirectory of `examples/` is selected by its path, its directory or the node
  id pytest prints for it, and `--ignore` leaves an example directory out: the shared example tests
  collect the examples directory by directory, as pytest's own directory walk does, where before
  every one of these was a usage error or ignored.
- A file that is not UTF-8 is reported where it ended in a `UnicodeDecodeError`: a notebook or a
  page is `unreadable` in `check_pair` and `check_page` (a page whose script is not UTF-8 too), an
  example script is a `RunError` from `execute_example`, and a Markdown file or `mkdocs.yml` is a
  corpus problem. A notebook cell with no `cell_type` is `unreadable`, where it raised `KeyError`.
- `no-backend-forcing` reports a backend setting the example writes, into the environment or with
  `jax.config.update`, where it reported any string naming one: reading
  `os.environ.get("CUDA_VISIBLE_DEVICES")` is no finding. `no-env-writes` counts `os.environ`,
  `putenv` and `unsetenv` under whatever names the example's imports give them, and only those: a
  mapping of the example's own named `environ` is no finding, and `import os as o` no longer hides
  `o.environ[...] =`. It reports python-dotenv's `load_dotenv()`, which writes the environment.
  `gpu-check` reports an example not declared GPU-required that calls `require_gpu()`, which
  would stop every run without a GPU.
- `no-arguments` reads `sys.argv` under whatever name the example's imports give it:
  `import sys as system` no longer hides `system.argv[1]`.
- A run whose checkout changed fails saying the repository changed while the run was in
  progress, and that the check cannot tell the example's writes from another writer's, where it
  said the run wrote the paths; an editor's save, a commit or another run in the same checkout
  changes it too. The guide says to leave the checkout unchanged while an example runs.
- **Breaking:** a page shows the repository root as `<repo>`, as it shows the other roots
  (`<outputs>`, `<env>`, `<python>`, `<tmp>`), where it showed `.`: the root before a full stop
  read `..`, the parent directory. A page generated before needs generating again.
- A repository with no `pyproject.toml` is refused as one without the `[tool.substrax.examples]`
  table is: `read_examples_config` raises `LookupError`, the shared example tests stop with a
  usage error where pytest reported an internal error, and `substrax-notebooks` exits 2 where it
  ended in a traceback. `substrax-notebooks convert` reports a script that is not UTF-8, converts
  the others and exits 1.
- `substrax-notebooks convert` and `page` write the notebook and the page with `\n` line endings
  on every platform, through `substrax.notebooks.text.write_utf8`; on Windows they wrote `\r\n`,
  so a file's bytes depended on the machine that made it.
- The example tools need git 2.30 or later, which the guide and README now state: the change
  check counts untracked files without `ls-files --deduplicate`, a git 2.31 flag that did nothing
  there, since its output is a set.
- The API reference renders `substrax.notebooks.text`, which its module table listed with no
  entry; a test requires an entry for every public `substrax.notebooks` module.
- The docs say what the code does: README's `check_pair` row names the exact-bytes check, the
  run's docstring the whole write check (deletions, HEAD, the index, hooks), pyproject's comments
  the module that starts the kernel, and the settings' illustrations use placeholders where they
  showed one repository's URL and dataset message.

## [0.1.26] - 2026-11-12

### Added

- `python-gates` runs the tests in shards: a caller's `test-shards` (`"[1, 2, 3, 4]"`) splits the
  suite into that many pytest-split groups per Python, one job each, every shard of a run ordered
  by the run's id as its `--randomly-seed`, so each test runs in exactly one shard. A new coverage
  job combines each Python's shards, one or many, and holds them to the configured floor and the
  changed-line floor: each shard hands on its data as `.coverage.shard-<group>`, and the job
  downloads them side by side. The default, `"[1]"`, runs the suite whole, and the shards run all
  at once except on macOS, which keeps two runners at a time. substrax's own CI runs four shards
  per Python.
- One way to write, pair, page and test a repository's examples, with the `notebooks` extra.
  `docs/guides/writing-examples.md` is the guide every repository's examples follow, and
  `docs/guides/example_template.py` the starting point.
  - `substrax.notebooks.pairs`: `convert` writes an example script's clean `.ipynb`, and
    `check_pair` passes only when the committed notebook is exactly what `convert` writes. Both
    read the script through `substrax.notebooks.source.read_source`, as the conformance rules
    do: UTF-8 with a byte order mark dropped, and `ExampleSourceError` for any other encoding,
    which `check_pair` reports as an unreadable pair.
  - `substrax.notebooks.run.execute_example` runs a clean copy of an example as a notebook, in a
    kernel on this interpreter from the repository root, without the user's IPython profile, and
    gives the example what `python <script>` gives it: its own directory first on `sys.path`, its
    path in `sys.argv` and `__file__`, and a clean exit when `main()` exits as Python exits with
    status 0: a code of `None` or an integer 0, so `sys.exit(0.0)` fails as it does in Python. That
    setup is `substrax.notebooks.kernel_setup`, a module whose source a hidden cell runs in a
    namespace of its own, so the kernel never imports substrax. The kernel's environment is the
    caller's without the variables pytest writes into its own process (`PYTEST_CURRENT_TEST`,
    `PYTEST_VERSION`), so a run inside a test session captures what the example writes to file
    descriptors 1 and 2, as a run outside one does. One
    budget covers the run from the kernel's start to its report after the example's last cell,
    substrax's own setup and report included, and a cell still running when it ends is stopped; a
    budget that is not a finite number above zero is refused. The run fails at the first exception a
    cell raises, as a script run does, a `raises-exception` cell tag included, and when its kernel
    does not start, it passes its budget, its kernel dies, or it writes or removes a file the
    repository tracks, writes an untracked file it does not ignore, a file already changed before
    the run included, or changes HEAD, the index or the hooks directory; a `RunError` names the
    exception the example raised in `raised` and its class in `raised_class`, by the qualified name
    the kernel recorded after the cell, or `None` where it left no readable record; neither `raised`
    nor the message holds terminal control sequences.
    It returns each cell's outputs, consecutive outputs of one stream merged however the kernel
    flushed them and text after a figure kept after it, the run's provenance and what `main()`
    returned, written by a reporter bound before the example runs, so the example's `print`,
    standard output and threads cannot disturb it; a failure while reporting is substrax's, not the
    example's.
  - `substrax.notebooks.pages`: `generate_page` writes `docs/examples/<path>.md` from a run, opening
    with the example's title, its first cell's leading level-one heading written with `#` or
    underlined (a first cell with none is left whole, the header before it), then where and how long
    it ran, links to its script and notebook, and the command that runs it, the example's path
    quoted for the shell. In the run's outputs, the run's artifact directory (`<outputs>`) and the
    repository, environment, temporary and home directories, each as given or resolved through
    symlinks, become placeholders where they start a path, punctuation after them included, and a
    page whose outputs still hold a local path, a Windows one in either backslash spelling included,
    is refused; terminal control sequences are removed, and ipykernel's per-process cell directory
    under the temporary directory loses its number, so a page reads the same on every regeneration,
    while text the example prints is kept as printed; the code, header and provenance are published
    as they are, and every line ending is `\n`, a lone carriage return an output displayed included.
    The page records the sha256 of its text, of its provenance record and of each figure as written.
    The record, `{"provenance": ..., "page": ...}`, is written and read through `substrax.records`:
    a field missing, undeclared or of the wrong type makes the page `unreadable`, and
    `read_provenance` raises `ValueError` for it. `Provenance` holds its outputs as tuples.
    Regenerating a page removes the figures its last generation wrote, still as written, and keeps
    anything else in the figures directory, another example's page or a file put there by hand, and
    the header's links are percent-encoded. An example whose figures directory,
    `docs/examples/<path>_files`, is the page directory of examples under `examples/<path>_files` is
    refused before its run, and `check_page` reports such a page as `figures-directory-taken`.
    `check_page` checks a committed page without running anything, reporting one made from another
    version of its script as `stale`, a Windows checkout of the same script being the same version,
    one changed since it was written as `edited`, a figure its record lists and the directory lacks
    as `missing-figure` and a figure file the record does not list as `stray-figure`, image syntax
    an output prints read as text; `compare_with_run` also compares its output kinds with a fresh
    run, standard error left out before the text on either side of it is joined, so a warning one
    machine prints and another does not changes no kind.
  - `substrax.notebooks.terminal.strip_terminal_controls` removes every ECMA-48 control from text,
    colours, hyperlinks (keeping their text), window titles, device control strings and character
    sets alike, in one linear scan; pages and run errors use it.
  - `substrax.notebooks.conformance.check_example` applies the guide's mechanical rules by the ids
    the guide names them by. A file that is not UTF-8, opens with a byte order mark, or writes a
    markdown cell as comments is a finding rather than an error, through every rule, as is a cell
    marker carrying an option (a `tags=` or `active=` value, `[raw]`), which the notebook run
    obeys and `python <script>` does not; jupytext reads each marker to decide; and an
    `async def main` is a `main` finding. It takes the repository's settings from its caller,
    which reads them once, and the `page` rule holds the page to them. Markdown cells are read
    as CommonMark reads them, through markdown-it-py as pages are, so a heading in a backtick or
    tilde fence or an indented code block opens no section, and `## Setup ##` is the Setup section.
    A GPU-required example whose Setup does not call `substrax.devices.require_gpu()`, with no
    arguments (an argument would check devices of the example's choosing), right after its imports,
    as a statement of its own or an assignment's value with nothing but a docstring between, is a
    `gpu-check` finding; the call may be reached through `substrax.devices` or
    `substrax.devices.info`, under the names the imports before it bind. `Tier` and `Devices`
    enumerate the values the metadata table's fields may take.
    `typed-keys` finds `PRNGKey` imported by name as well as reached through `jax.random`.
    `no-env-writes` finds an example that writes the environment (`os.environ[...] =`, `setdefault`,
    `update`, `pop`, `del`, `putenv`, `unsetenv`); a backend setting written stays
    `no-backend-forcing`'s finding alone. It and `substrax.testing.source_scans.writes_environment`
    share one recogniser, `substrax.notebooks.environment_writes.environment_writes`.
    `no-expected-output` finds a comment or a line of prose that opens by stating an output:
    Expected, Sample or Example output, or Expected followed by `:` or `(`, in a comment
    (trailing ones included), a heading or a paragraph; a bare `Output`, which names what code
    returns, a shape or a figure, is no claim.
    `names` finds a part of an example's path below `examples/`, a directory or the file name, that
    is not `snake_case` or opens with a number.
    `title` also finds a title that names a tier (Quick Reference, Tutorial, Advanced Guide).
    `metadata` also finds a table that does not directly follow the title or does not open with
    its `| Metadata | Value |` header and delimiter row.
    `setup`, `results`, `troubleshooting` and `next-steps` check what each section holds: one Setup
    code cell with every module-level import, Results under `###` titles, a `###` per Troubleshooting
    entry, and Experiments to Try as Next Steps' only subsection; on a broken outline they leave
    the one finding to `skeleton`.
    `no-arguments` finds an example that reads `sys.argv` beyond `[0]`, or imports a command-line
    parser (`argparse`, `optparse`, `getopt`, `click`, `typer`, `fire`, `docopt`).
    `no-backend-forcing` also finds a device chosen in code: a platform given to `jax.devices` or
    `jax.local_devices`, a `backend=` argument (a `None` asks for jax's default and is none),
    `jax.default_device` or the `jax_default_device` setting. Both rules read a name as the module's
    imports bind it, those in a module-level `try`, `if`, `with`, loop or `match` included, the last
    import of a name deciding: a function's or class's own parameters, assignments and imports are
    not followed.
    `main` also finds a guard that calls `main()` with keyword arguments, as it did positional ones.
    A markdown cell marked `[md]` is read as one, a raw `r"""` cell is a triple-quoted string, and a
    cell written as a one-line string is named as one rather than as comments.
  - `substrax.notebooks.config` reads a repository's `[tool.substrax.examples]` settings,
    including the page-size limits, which follow Documenter.jl's: `page` warns above
    `page_size_warn_bytes` (100 KiB) and refuses a page above `page_size_bytes` (200 KiB), figures
    not counted, `page_size_exempt` naming examples not measured; `check_page` reports a committed
    page over the limit as `too-large`, and it and `compare_with_run` take the settings.
    A `page_size_exempt` entry is an example's path as its page records it, `examples/<path>.py`,
    and one in another form, or naming no example, is refused.
    `distribution` is the repository's `[project]` `name`, never a key of the table, and a
    pyproject.toml without one is refused; each page records its installed version beside
    Python's, jax's and substrax's.
  - `substrax-notebooks convert | check | page | test`, and the `example-conformance` pre-commit
    hook, which runs `check` on the examples a commit changes; `check` and `page` refuse a
    repository with no `[tool.substrax.examples]` table or `[project]` `name`, or one holding
    settings no run can be held to, with exit code 2. `test` runs pytest on `examples` and, where it
    exists, `tests/examples` (or the paths given) with `examples_pytest_options`, without the
    repository's pytest configuration (it reads an empty one of substrax's, so no ini key of the
    repository reaches it, and a test of results in a walked directory is collected by pytest's
    default naming, one named as a path whatever its name) and
    conftests, any plugin it does not name (`--disable-plugin-autoload`) or the caller's
    `PYTEST_ADDOPTS` and `PYTEST_PLUGINS`, so no unit-test timeout or coverage floor reaches a run
    and each kernel gets the environment a script run gets; `--changed-since REF` is
    the suite's `--examples-changed-since`, and its exit code is pytest's. It reads the settings
    first, refusing unusable ones and a path outside the repository with exit code 2, and gives
    pytest the repository as its rootdir; naming substrax's configuration file with `-c` is what
    keeps an ancestor's ini file out, since pytest then searches no ancestor.
  - `substrax.testing.example_suite`, a pytest plugin `substrax-notebooks test` loads and a
    repository configures in its pyproject (settings no run can be held to, and an example reached
    through a symlink, are usage errors): per example, a guide check and a run compared with its
    page, and one check of the examples as a whole (`substrax.notebooks.corpus.corpus_problems`,
    beside the change selection, `reaches_every_example` and `is_touched`), among it that an example
    makes every page and figures directory under `docs/examples` (a `*_files` directory holding an
    example's page is that page's directory, not an orphan; a tracked document deleted and not
    staged is not read); `--examples-changed-since=REF` runs the
    examples a change touches, `REF` a commit even when it looks like a git option, a usage error
    when it names none, untracked files counted and only the paths below the repository root, as in
    a monorepo, every example when a file under `examples/` that no example owns (a helper, data)
    changed, and the `example_run` fixture gives a repository's own tests the session's one run. The
    examples run in their own invocation, `substrax-notebooks test`, the tests of their results
    under `tests/examples`; `example_run` fails a test in a session that did not collect the
    example's run and skips one whose run `--examples-changed-since` left out. The suite's own
    checks run before any other test, in the order pytest gives them, so a test of an example's
    results reads the run the example's item made, whatever order pytest-randomly or the command
    line gives. A run is skipped as unavailable only when the exception it raised holds a configured
    `unavailable` message, and a message every raised exception holds (`""`, `" "`, `":"`, `": "`)
    is refused. A `GPU-required` example whose run raised `GPUUnavailableError`, as `require_gpu()`
    does without a GPU, is skipped with every test of its results, before the `unavailable` messages
    are read. The class is known by the qualified name it carries,
    `substrax.devices.info.GPUUnavailableError`, which the kernel records whatever raised it, so a
    class of the example's own with that name and message carries another; an example that rewrites
    its classes, IPython's callbacks or the run's files alters its own run, which the check does not
    guard. Another example raising the class is held to the `unavailable` messages like any failure.
    A GPU lane runs `substrax-devices --require-gpu` before the examples and sets no platform, so it
    fails without its GPU and keeps the CPU backend host callbacks need. It probes no device, never
    imports jax in the pytest process and loads none of substrax's other testing plugins, so
    `substrax.testing.pytest_plugin`'s markers and per-test check of jax's configuration reach a
    repository's own tests only where the repository enables them.
- `substrax-devices` prints the platform, jax's version, the default backend and each visible
  device; `--require-gpu` exits 1 unless the default backend is a GPU.
- `substrax.devices.require_gpu()` returns the devices when jax's default backend is a GPU and
  raises `GPUUnavailableError`, naming the backend, otherwise; `substrax-devices --require-gpu`
  applies it.

### Removed

- **Breaking:** `substrax.testing.source_scans.is_main_guard`. The one `__main__` guard
  recogniser is `substrax.notebooks.kernel_setup.is_main_guard`, which the source scans, the
  conformance rules and the run share.
- **Breaking:** `substrax.testing.run_example`, `ExampleRun`, `ExampleTimeoutError` and
  `unavailable_reason`. An example runs one way, as its clean notebook. A repository's example
  tests move to `substrax.testing.example_suite`; a test that read `run.summary` reads the
  `example_run` fixture's `.returned`; the messages passed to `unavailable_reason` become the
  `unavailable` setting of `[tool.substrax.examples]`.
- **Breaking:** `substrax.examples.discover_examples`'s `include` filter. Every example is
  discovered the same way, as the shared example tests discover it; a caller that keeps only some
  names filters the list it returns.

### Changed

- The macOS night runs the gates on `macos-15`. GitHub retires the `macos-14` image on
  2026-11-02 (actions/runner-images#13518), and its scheduled brownouts already cancel jobs that
  ask for it.

### Fixed

- The compute example job in the README, the compute page and `substrax.compute.config` lists
  `platforms = ["cuda", "cpu"]`. With `cuda` alone jax starts no CPU backend, so a job copied from
  it failed at its first host callback (`jax.debug.print`, `jax.pure_callback`, `io_callback`).
- `python-gates` builds each job's environment on the Python the job names, whatever a caller's
  tracked `.python-version` says. The lint, test, security and docs jobs set `UV_PYTHON`.
  `uv sync` had replaced the venv `uv venv --python` made with one on the pinned version, so a
  caller pinning 3.12 ran its "3.13" test leg on 3.12.

## [0.1.25] - 2026-10-30

### Fixed

- `substrax.testing.report(value)` takes what `json.dumps` takes, as the `print(json.dumps(value))`
  it replaces did. 0.1.24 typed `value` as `JsonValue`, whose `list` and `dict` are invariant, so
  a type checker refused a correctly typed caller passing a `dict[str, str]` or a `list[bool]`. A
  value JSON cannot hold still raises `TypeError`, and nothing is written.

## [0.1.24] - 2026-10-30

### Changed

- **Breaking:** a `run_python` child sends its result with `substrax.testing.report(value)`, and
  the parent reads it with `ChildResult.report_as(shape)`, or `report_json()` for a value it
  narrows itself. `ChildResult.last_json()` and `last_json_as()` are removed. They parsed the last
  line of standard output, which a library shares with the child: datarax's multi-process tests
  failed when Gloo wrote
  `[Gloo] Rank 1 is connected to 1 peer ranks...` after the child's report. The report now goes to
  a file `run_python` creates and names in `SUBSTRAX_CHILD_REPORT`, which no library writes to.
  `ChildResult.report` holds the text, or `None` when the child sent none. A child reports once.
  `run_example` reads `main()`'s summary the same way, so an example's own output no longer
  reaches it. Move each child's `print(json.dumps(value))` to `report(value)`, and each
  `last_json()` to `report_json()` and `last_json_as(shape)` to `report_as(shape)`.

### Fixed

- The `already-tested` action reads a merged pull request's checks on a private repository. It
  asked `gh pr view --json statusCheckRollup`, whose query also reads each check's workflow run,
  which a token reads there only with `actions: read`; the lookup failed, and every merge to
  txpert-nnx repeated its pull request's work. The action now sends its own `checks.graphql`, which
  reads only check conclusions and status states, so the calling job needs `contents`,
  `pull-requests`, `checks` and `statuses` read. A lookup that fails says why in the log instead
  of discarding the error.
- The same action no longer reads a pull request with no checks as proven: such a merge, and one
  whose pull request has checks past the first 100, runs its jobs.
- `python-gates.yml` runs Bandit once, as the engineering guide's gate (`-ll`). A second run that
  only wrote `bandit-report.json` used Bandit's default threshold, so a Low finding the gate passes
  would fail the Security job; the report and its artifact are gone, and the job log lists each
  finding.

## [0.1.23] - 2026-10-28

### Added

- The `main-moved` composite action reports whether a branch has moved since a workflow's last
  successful scheduled run (output `unchanged`, inputs `workflow` and `branch`), so a nightly
  workflow on scarce runners stands down on a quiet night. Only a scheduled run compares; a manual
  run, a failed lookup or a first night always runs. Consumers pin it by commit, as with
  `already-tested`. substrax's own macOS workflow uses it in place of its inline comparison.
- A `.pre-commit-hooks.yaml` with the hook `no-dependabot-config`, which fails while
  `.github/dependabot.yml` or `.github/dependabot.yaml` is tracked. It uses pre-commit's `fail`
  language, so it runs no code and installs nothing. A repository whose CI runs pre-commit adds it
  in place of its own `test_dependency_updates.py`, pinned by commit:

  ```yaml
  - repo: https://github.com/avitai/substrax
    rev: <commit>
    hooks:
      - id: no-dependabot-config
  ```

  substrax's own tests run the hook over its tree, in place of its `test_dependency_updates.py`.
- The reusable workflow `.github/workflows/python-gates.yml`: the engineering guide's Required
  gates, defined once for every stack repository.
  - Lint: the lock check, `pyright --warnings` and every pre-commit hook.
  - Test: pytest with the repository's coverage floor and an 80% floor on changed lines.
  - Security: the `audit-lock` action, then Bandit.
  - Build: `uv build`, `twine check --strict` and a clean-install import, isolated so the wheel
    imports rather than the source tree, that fails when the package's `__version__` differs from
    the installed distribution's. The first Python leg uploads `dist/` as the artifact
    `python-package-distributions`, which a repository's `publish.yml` releases.
  - Docs: a strict docs build on every pull request.

  Every action is pinned by commit and one uv version is pinned for all. A repository calls it at
  the job level, pinned by commit, and ends its own `ci.yml` with one `required` job that needs
  every job, the check its main-branch ruleset requires:

  ```yaml
  gates:
    needs: already_tested
    uses: avitai/substrax/.github/workflows/python-gates.yml@<commit>
    with:
      package: <import name>
      already-tested: ${{ needs.already_tested.outputs.skip }}
      only-security: ${{ github.event_name == 'schedule' }}
  ```

  The other inputs cover what differs between repositories: `sync-args`, `docs-sync-args`,
  `python-versions`, `pytest-args`, `test-env`, `import-modules`, `os` and `uv-version`.
- The `skypilot` backend's copy transport, `[tool.substrax.compute.backends.skypilot.copy]`, for
  providers that cannot mount buckets, such as RunPod and Vast. SkyPilot copies each mount's
  local source onto the cluster, read-only, and the worker runs under bubblewrap with the system,
  the project and the inputs read-only (`network_isolation = true` also takes its network away).
  `fetch` copies the outputs over rsync and verifies them against manifests of the remote
  directory taken before and after the copy; the cluster stays up until
  `SkyPilotBackend.teardown(handle)` or its `lifetime_minutes` timer removes it.

### Changed

- **Breaking:** a run handle records the backend settings it was submitted with
  (`RunHandle.settings`, required), and `substrax-compute` rebuilds the backend from them, never
  from the project's current configuration, so editing a project no longer redirects its earlier
  runs. A backend passes its validated settings to `new_run(spec, project, settings=...)`.
  Handles are of version 2, and a version-1 handle is refused, since it holds no settings to
  rebuild its backend from: remove the records of runs submitted before this release from the
  state directory's `compute/runs/`. `substrax-compute status` lists every run it can read,
  names each record it cannot with the reason, and exits 1. `RunStore.handles()` is replaced by
  `RunStore.read_all()`, which returns both.
- **Breaking:** the `skypilot` backend runs SkyPilot through its public SDK, in SkyPilot's own
  interpreter (`sky_python`, by default the `python` beside the `sky` command), and reads its
  native request and queue records instead of the `sky` command's output. A launch records its
  intent and SkyPilot's request id before it waits, so an interrupted one is reconciled rather
  than submitted again. `cancel` cancels that request and the job and tears the cluster down,
  attempting every step and raising an `ExceptionGroup` of the failures, which
  `substrax-compute cancel` reports with exit code 1; a run that already ended is left as it is,
  and `teardown(handle)` removes its cluster. A job status the backend does not know raises
  instead of reading as failed; `FAILED_DRIVER` reads as failed. The transport's settings move
  into a table of their own: `outputs_bucket` and `buckets` go under
  `[tool.substrax.compute.backends.skypilot.bucket]`, and a backend configures exactly one of
  `bucket` and `copy`.

- substrax's CI is one workflow, `ci.yml`. It calls `python-gates.yml`, adds the Orbax-floor
  checkpoint tests and the derived-status check, and ends in the `required` check. The Quality
  Checks, Security, Documentation and Build Verification workflows are folded into it, so a pull
  request no longer runs pyright seven times or checks the build twice. A merge no longer repeats
  Security and the build, Lint runs on main so the pre-commit cache is saved there, and the weekly
  audit and a merge's run no longer cancel each other. The macOS night calls the same gates on
  `macos-14`.

- The `audit-lock` action audits each export against both of pip-audit's vulnerability services,
  PyPI and OSV, and counts the advisories of both: either can lack one the other reports. On a
  datarax lock OSV reported 16 advisories where PyPI reported 13, among them nbconvert
  CVE-2026-114140 (high). An advisory both services report is one finding, and an ignore naming
  any alias either service gives covers it.
- substrax's CI audits its own lock with the `audit-lock` action, covering every extra, and no
  longer runs pip-audit on an environment synced with the `dev` and `test` extras, which never held
  the packages only the `mlflow` and `wandb` extras resolve.
- **Breaking (release process):** `publish.yml` runs the whole of `ci.yml` on the commit it
  releases and publishes the distributions the gates' Build job built and checked, the artifact
  `python-package-distributions`, in place of a build of its own. Before anything reaches PyPI, a
  release checks that version against the tag: the run must be on `refs/tags/v<version>`, which a
  `target=github-release` run is only when started from its tag (`gh workflow run publish.yml
  --ref vX.Y.Z ...`), and its `version_tag` must name the same tag. Every action in every
  workflow and composite action is pinned by commit, which a test checks.

### Fixed

- A compute task runs in its own process group, and the worker kills the whole group when the
  task ends, times out or is cancelled, so a descendant no longer outlives its task holding its
  log pipes open. The worker turns SIGTERM and SIGINT into that cleanup, so cancelling a local
  run stops its task tree, a task that ignores SIGTERM included.
- The lockfile resolves the fixed releases of nine packages pip-audit reports: aiohttp 3.14.5,
  certifi 2026.10.23, filelock 4.2.4, pillow 13.0.0 and virtualenv 21.14.13, and gitpython 3.2.1,
  mlflow 3.17.2, opentelemetry-api 1.45.1 and werkzeug 3.1.9, which only the `mlflow` and `wandb`
  extras resolve. mlflow-skinny, mlflow-tracing, opentelemetry-sdk,
  opentelemetry-semantic-conventions, python-discovery and yarl follow.
- The lockfile resolves Mako 1.4.3, which fixes PYSEC-2026-4243 (CVE-2026-102991; 1.4.1 was locked)
  in the `mlflow` extra, through alembic. pip-audit's PyPI service does not report it, and OSV does.
- When pip-audit exits without writing its report, the `audit-lock` action stops with a message
  naming the vulnerability service and pointing at pip-audit's own error, instead of a
  `FileNotFoundError` for the missing report. pip-audit exits 1 both on an advisory and on a
  service error, such as an OSV `500`, and only the first writes a report.
- The `audit-lock` action audits a lock that holds git-sourced packages. The export carried
  hashes, which put pip-audit in hash-checking mode, where the first requirement without one
  ended the audit before any package was checked. The export now omits them. pip-audit then
  reports each git-sourced package as not auditable, and the action names it in the log and the
  step summary, and audits the rest. The hashes checked nothing, since pip-audit downloads no
  package here. On datarax's lock, the advisories found and the verdict are unchanged.

## [0.1.22] - 2026-10-10

### Changed

- `substrax.testing.counted_calls` counts only the block's own threads: the thread that opened it
  and every thread started after it opened. A thread already running Python when the block opens
  is left out, so a library's timer thread (tqdm's progress-bar monitor wakes every 10 seconds and
  runs 7 functions) no longer adds its calls to whichever pass it woke in and makes
  `per_iteration` raise `UnevenCountError`. Work handed to a thread pool created before the block
  is left out with it. A thread is told apart by the frame its Python execution started in, since
  CPython reuses the id of a thread that ended and, on 3.12, `threading.current_thread()` returns
  a stale placeholder for a new thread on such an id until the thread registers itself.

## [0.1.21] - 2026-10-09

### Added

- `substrax.testing.counted_calls` counts the Python functions a block starts, on every thread,
  through `sys.monitoring` (Python 3.12+), so a test can bound a code path's work by count
  instead of wall time. `by_package` groups the starts by package, and by qualified name for the
  packages in `named`, leaving out `threading` and `queue`, whose counts depend on thread timing.
  Automatic garbage collection is off inside the block and one collection runs at its end, so
  finalizers are counted at a fixed point. `per_iteration` returns the exact per-iteration count
  from a short and a long pass and raises `UnevenCountError` for a count that does not divide.
  `weights` count calls by callable and first argument; `substrax.testing.jax_calls` provides
  `jit_dispatch`, `device_put` and `device_put_leaves`. The block takes a free `sys.monitoring`
  tool id, 3 and 4 first so coverage.py's `sysmon` core and `cProfile` keep theirs, and frees it
  when the block ends or raises.
- The `audit-lock` composite action audits every extra a uv project's lockfile resolves. It
  exports the extras from `uv.lock` in groups that respect `[tool.uv] conflicts` and runs a pinned
  pip-audit (`uvx --from pip-audit==<version>`, input `pip-audit-version`) on each export with a
  fresh advisory cache, so the audit covers extras no environment installs and cannot read a stale
  cache. It fails on an advisory the consumer's `[tool.substrax.audit-lock.ignore]` table
  (advisory id or alias to a non-empty reason) does not name, and on an entry of that table no
  advisory matches any more. Consumers pin it by commit SHA, as with `already-tested`, and run
  `astral-sh/setup-uv` before it.

### Removed

- Dependabot version updates: no bot opens dependency pull requests; dependency updates come
  from pull requests the maintainers open. Dependabot alerts are unaffected.

### Fixed

- The lockfile resolves multidict 6.9.1, which fixes CVE-2026-104874 (6.7.1 was locked).
- A test skipped by the pytest plugin's `devices` or `accelerator` marker is reported at its own
  location, as a `skipif` written on the test is. The plugin skipped from its own module, so
  `-rs` named `substrax/testing/pytest_plugin.py` for every such skip and merged the tests with
  one reason into one entry; it now adds a `skipif` marker to the test before pytest evaluates
  the test's marks.
- The `already-tested` action finds the pull request a push merged by asking GitHub which merged
  pull request produced the pushed commit (`commits/{sha}/pulls`, the pull request whose
  `merge_commit_sha` is that commit). It read the number from a `(#N)` subject suffix, which only a
  squash merge writes, so after a rebase merge it re-ran every job on a tree its pull request had
  already tested.

## [0.1.20] - 2026-09-28

### Fixed

- `reduce_mean`, `reduce_sum`, `reduce_max`, `reduce_min`, `reduce_mean_collective`,
  `reduce_sum_collective` and `all_gather` reduce every array leaf of a nested tree again, as in
  0.1.18; 0.1.19 reduced only top-level arrays, so a gradient tree passed through unreduced. They
  take and return the same tree type.

### Changed

- CI runs only what a change needs. A push to `main` whose tree its pull request already tested,
  with every check of that pull request succeeded, stands down the CI and Quality jobs that would
  repeat it (the `already-tested` action; a pending or cancelled check keeps the merge tested).
  macOS runs in `macos.yml` nightly when `main` has moved, on demand, and on the release commit
  before its tag (RELEASING.md), never on a push or pull request; the macOS build calls Build
  Verification. Quality's pre-commit skips the `pytest` hook, since the test job runs the suite on
  both Python versions.
- The documentation workflow checks the strict site build on pull requests and on `main`, and no
  longer pushes the site to a `gh-pages` branch: Read the Docs builds and hosts it.
- The documentation home page includes the README's summary, subpackage table and requirements
  (`pymdownx.snippets`), so they have one source; the home page's own copies had lost the
  `compute`, `optim` and `rng` rows.

## [0.1.19] - 2026-09-28

### Added

- `place_batch_on_shards(batch, sharding)` takes a pytree prefix of the batch whose leaves are
  shardings, one per subtree, besides a single sharding: rows split on the data axis and a
  batch-level value replicated, on one process or several.
- `substrax.testing.compiles`: `compiled_programs()` records the XLA programs jax compiles inside a
  block, by name, and `expect_compiles(count)` fails a block that compiled a different number
  (`CompileCountError`). The listener lives for the block only.
- `substrax.nnx_typing.NnxState`, the state a module's `nnx.split` returns (nested states and
  `Variable`s holding arrays), for annotations that need flax; `substrax.typing` stays importable
  without jax.
- `substrax.testing.gradients`: `check_parameter_gradients` and `check_input_gradients` compare a
  module's gradient, in its `nnx.Param`s or its input, with finite differences in float64 (forward
  and reverse, or reverse only for a `custom_vjp`), return it, and refuse an all-zero gradient
  unless allowed.

- A compute job requests CPU cores and memory besides its accelerator, in one `Resources` record
  (`resources = { accelerator = ..., cpu = 8, memory_mib = 32768 }` in its table): Modal's `gpu`,
  `cpu` and `memory`, SkyPilot's `accelerators`, `cpus` and `memory` as minimums.
- The run manifest records the devices the run's JAX saw (`RunDevices`: the platform and each
  device's kind), from a child probe with the job's runtime before the first task; a failed probe
  leaves `devices.log` and does not stop the job.
- `ChildResult.last_json_as(shape)` reads a child's last line as JSON of `shape` (a `TypedDict`
  or a type such as `dict[str, list[str]]`), validated by pydantic in strict JSON mode.
- `substrax.devices.DeviceLike`, the protocol a `jax.Device` satisfies (jaxlib ships no stubs for
  it), and `visible_devices()`, `jax.devices()` typed as it.
- `substrax.typing.CheckpointState`, the state a `Checkpointable` hands a checkpoint, and
  `substrax.nnx_typing.PathEntry`, an entry of a jax key path.

### Changed

- A job's `accelerator` moves into its `resources` (`JobSpec.resources.accelerator`, and
  `resources = { accelerator = ... }` in the job table).
- The job spec (`JOB_SPEC_VERSION` 2) and the run manifest (`MANIFEST_VERSION` 2) change layout; a
  spec or manifest of another version is refused naming both, so a run is submitted, run and read
  by one substrax release.
- `place_nnx_state_on_shards`, `update_with_line_search` and `spmd_train_step` annotate states,
  filters and optimizers with their types (`NnxState`, flax's `Filter`, `nnx.Optimizer[M]`) instead
  of `Any`.
- CI requires 80% coverage of the lines a pull request changes (`diff-cover` against `main`, on
  the ubuntu/3.12 test leg), besides the package-wide 80%; `diff-cover` joins the `test` extra.
- `Any` is replaced by the type each value has: the checkpoint store's Orbax manager, handler,
  item trees and dtypes; `create_optimizer[M]` returns `nnx.Optimizer[M]` and
  `current_learning_rate` takes any `nnx.Optimizer[M]` (the type parameter is invariant, so an
  `nnx.Optimizer[nnx.Module]` parameter refused every concretely typed optimizer); the weight-decay
  masks, key paths and optimizer-state leaves; images as `NDArray[np.generic]`; hyperparameters,
  W&B config and artifact metadata as `Mapping[str, object]`; devices as `DeviceLike`. `Any`
  stays, named where it stays: checkpoint state (`CheckpointState`, as Grain, PyTorch and flax
  type it), pytrees (`PyTree`), callback logs, and the W&B and MLflow run objects, whose SDKs are
  optional extras. ruff's `ANN401` now refuses a new bare `Any` parameter or return.
- The SPMD collectives take a flat mapping from metric name to value, `Mapping[str, V]`, and
  return `dict[str, V | jax.Array]`; a nested dictionary is a value that passes through.
- `substrax.tracking` accepts NumPy's `ArrayLike` (it converts with `np.asarray`) and imports
  neither jax nor an optional backend, which a fresh-interpreter test pins.
- `etils[epath]` is a declared dependency: the store hands Orbax's per-array metadata reader the
  `epath.Path` it declares.

### Removed

- `DevicePlacement.get_device_info()`: `detect_devices()` and `DevicePlacement.hardware_type`
  hold the same facts.
- `ShardingStrategy.get_sharding_constraints()`, which returned the strategy's `axis_name` and
  `mesh_axis` attributes as a dictionary.

### Fixed

- The local compute backend observes whether its worker is alive before reading the run's
  manifest; read the other way round, a run finishing between the two checks was reported failed.
- `place_batch_on_shards` places a NumPy scalar leaf (it came back unplaced) and refuses a leaf
  with fewer dimensions than its sharding splits, naming the leaf's path.
- The version has one source, `pyproject.toml`; `substrax.__version__` reads it from the installed
  package. It was read from `src/substrax/__init__.py`, which uv does not watch, so an editable
  install could report, and checkpoint metadata record, an earlier version.
- `substrax-compute` recognises a project that installs substrax from a local path by the lock's
  `source` (editable, directory or path); it inferred that from a missing version, which a static
  version now records.

## [0.1.18] - 2026-09-25

### Added

- `substrax.typing.Checkpointable`, the protocol of an object a checkpoint restores: `get_state()`
  returns a dictionary a checkpoint store writes and `set_state(state)` takes it back. A training
  loop checkpoints its data iterator (datarax's `Pipeline` already satisfies it), callbacks and
  extensions through it without importing their packages.
- `BestMetricTracker`, `EarlyStopping`, `EarlyStoppingCallback` and `CallbackList` are
  `Checkpointable`, so a resumed run stops at the epoch the uninterrupted run would have: the best
  value, the epochs without improvement and the stopping epoch survive a checkpoint.
  `CallbackList` keeps each stateful callback's state under its position and refuses a state
  saved from a list whose stateful callbacks stood elsewhere; a state with missing or unknown
  keys is refused.

### Changed

- `EarlyStoppingConfig` refuses a `patience` below 1, as `EarlyStopping` already did. With
  `patience=0` the callback stopped at the first epoch that reported the metric, improving or
  not.
- `EarlyStoppingCallback` applies an `EarlyStopping` to the logged metric instead of repeating
  its patience rule over a bare `BestMetricTracker`; the two share one stopping rule.

## [0.1.17] - 2026-09-25

### Added

- `update_with_line_search(model, optimizer, loss_fn, *, objective_changed)` steps an
  `nnx.Optimizer` whose transformation searches along its direction (`optax.lbfgs`), passing the
  `value`, `grad` and `value_fn` it reads. When `objective_changed` is false it uses the value and
  gradient the previous line search computed at the accepted point, saving one loss evaluation
  per step; when true (a new batch, resampled points) it evaluates them. The flag is required,
  so a changed objective can never silently reuse the previous one's values, and it is traced,
  so both answers run one compiled step. It runs under `nnx.jit`, `nnx.fori_loop` and
  `nnx.vmap`; under `vmap` the reuse predicate is batched, a batched `lax.cond` runs both
  branches, and the saving is lost (the result is unchanged).
- `switch_at(first, second, *, step)`: one transformation for `step` updates, then another, as a
  branch of the traced step (the Adam-then-L-BFGS schedule of Rathore et al., ICML 2024).
- `with_strong_state_types(transformation)` gives every weakly typed leaf of a transformation's
  initial state its own dtype explicitly. `optax.lbfgs` initialises three line-search counters
  weakly typed and its first update types them, so a step jitted per call compiled twice
  (optax PR #1108, closed unmerged). `switch_at` applies it; `update_with_line_search` refuses a
  weakly typed state and names the adapter.

### Removed

- `substrax.spmd.reduce_gradient_tree`. It averaged each gradient array to a scalar. No
  reduction is right after differentiating: under `jax.jit` the gradient of a sharded batch's
  loss is already the full one, and inside `jax.shard_map` the loss is averaged before
  differentiating, since a replicated parameter's gradient arrives summed over the axis and
  averaging it afterwards is wrong by the axis size. `substrax.spmd` documents both.

### Fixed

- The multi-device tests run: the test environment emulates eight CPU devices
  (`JAX_NUM_CPU_DEVICES`), so the `@pytest.mark.devices(2)` data-parallel tests no longer skip on
  a one-device machine and in CI.

## [0.1.16] - 2026-09-20

### Removed

- The checkpoint format written by substrax 0.1.5 to 0.1.9, and everything that read it:
  `LegacyLayout`, `MODULE_ONLY_FORMAT2`, `Migration`, `MigrationRegistry`,
  `upgrade_checkpoints`, `python -m substrax.checkpoint upgrade`, the `legacy_layout` argument
  of `CheckpointStore.restore` and `read_metadata`, and the `registry` argument of
  `OrbaxCheckpointStore`. A checkpoint whose metadata does not name this format is refused with
  `UnsupportedCheckpointError` naming what it holds.
- The fixtures that format needed: the generator, the pinned environment that installed an old
  substrax to write them, and the CI step that ran it before the tests.

### Changed

- `CURRENT_FORMAT_VERSION` is 1. One format is read and written, so it carries the first
  number; a record naming any other version is refused. A record whose `format_version` is not
  an integer is left to the record's own validation, which names the field.

## [0.1.15] - 2026-09-20

### Added

- `substrax.compute` runs a project's jobs on a compute backend.
  - A `JobSpec` holds the tasks, accelerators, extras, `JaxRuntime`, environment, mounts and
    budget. It is a versioned record, and the worker refuses a spec version it does not read.
  - The worker, `python -m substrax.compute.worker`, runs every task from the project root.
    Each task gets `AVITAI_OUTPUT_DIR` set to its own directory, its own logs, and at most its
    own budget or what is left of the job's. The worker writes a `manifest.json` after each
    task.
  - The `ComputeBackend` protocol has three backends, found through the
    `substrax.compute.backends` entry-point group:
    - `local` runs on this machine.
    - `modal` runs on Modal and needs the new `modal` extra. Its image puts the locked
      dependencies in their own layer through `Image.uv_sync`.
    - `skypilot` drives the `sky` command of a separate SkyPilot installation and adds no
      dependency.
  - Jobs are declared under `[tool.substrax.compute]` and run with the new `substrax-compute`
    command: `run`, `status`, `logs`, `fetch`, `cancel`.
  - `substrax.testing.compute.BackendContract` holds the tests every backend must pass.
- `substrax.records.dump_record` writes a record as the JSON object `read_record` reads back.
  A record that sets `__pydantic_config__ = UNKNOWN_FIELDS_REFUSED` refuses fields it does not
  declare.
- `substrax.runtime.child_environment(runtime, env)` builds a child process's environment: the
  parent's, without its `JAX_*` and `XLA_*` variables, then `env`, then the runtime.
  `substrax.testing.run_python` builds on it.

### Changed

- `discover_examples` moved from `substrax.testing` to `substrax.examples`, since
  `substrax.compute` lists examples too and only tests import `substrax.testing`. Import it as
  `from substrax.examples import discover_examples`.
- The `dev` extra includes `modal`, which type-checking and testing the Modal backend need.

## [0.1.14] - 2026-09-18

### Added

- `substrax.records.read_record(record_type, data)` reads a frozen dataclass from a parsed JSON
  object through pydantic's strict JSON validation: each field is checked against its
  annotation (a number is never read from a string, a `bool` is not a number, nested
  dataclasses, `datetime`, enums and tuples read by their annotations), and a refused record
  raises `pydantic.ValidationError` with every field's path. pydantic (`>=2.10`, the first
  release that reads the recursive `JsonValue` alias) is a dependency.

### Changed

- `CheckpointMetadata.from_dict`, `Producer.from_dict` and the format-2 sidecar reader take
  `Mapping[str, JsonValue]` and read through `read_record`, so a field of a JSON type its
  annotation does not admit raises `pydantic.ValidationError`: a `step` of `"100"`, an `items`
  of `"model"`, an `epoch` of `2.5`. `to_dict` returns `dict[str, JsonValue]`.

## [0.1.13] - 2026-09-18

### Added

- `substrax.typing.JsonValue`, a value JSON can hold (a scalar, or a list or object of JSON
  values), in the stdlib-only module other packages can import without loading jax or Orbax.
  `substrax.checkpoint.metadata` uses it instead of defining its own. The shape follows Orbax's
  tree types.

### Removed

- `substrax.typing.Metrics`, `dict[str, Any]`, which nothing used.

## [0.1.12] - 2026-09-18

### Added

- `python -m substrax.runtime.managed_env write|show` writes and inspects the managed
  environment file a repository's `setup.sh` generates and its `activate.sh` sources, so the
  backend resolution and JAX settings live in one place instead of a `scripts/setup_env.py`
  copy per repository. The JAX settings are rendered by `runtime_environment`: the memory
  fraction is written as `XLA_CLIENT_MEM_FRACTION` and the deprecated
  `XLA_PYTHON_CLIENT_MEM_FRACTION`, which jaxlib refuses beside it, is always unset;
  preallocation and the memory fraction are written only for `cuda12` and `metal`. A
  repository adds its own variables with `--set NAME=VALUE`.
- `substrax.testing.source_scans`: the contract checks a repository runs over its own source
  without importing it. `import_time_lines` with `configures_logging` or `writes_environment`
  finds a module that configures the root logger or writes the environment at import;
  `unguarded_make_mesh_calls` over `documented_texts` finds a documented `jax.make_mesh` call
  without `axis_types`. The main guard is recognised only as `==` (in either operand order), and
  `os.environ |= ...` counts as a write. A corpus location that does not exist raises. substrax
  runs both checks over its own tree.
- A `dtypes` item in every checkpoint: `save` writes every array's dtype by item and leaf path
  as a JSON item beside the metadata record, and `restore` compares against it without opening
  the arrays. A checkpoint written without it (format 2, or format 3 from 0.1.10 and 0.1.11) is
  compared against Orbax's per-array metadata, which opens each array's store;
  `upgrade_checkpoints` rewrites such a root with the item. Readers from 0.1.10 and 0.1.11
  restore only the items they name, so they read the new checkpoints unchanged.

### Changed

- `OrbaxCheckpointStore.restore` refuses to give a saved array another dtype, raising
  `CheckpointDtypeMismatchError` with one `DtypeMismatch` (item, leaf, saved and restored
  dtype) per array: a template whose dtype differs, which Orbax cast to silently, and, without
  a template, a 64-bit array that jax creates at 32 bits while its x64 mode is off.
  `restore(..., cast_dtypes=True)` accepts the cast; `CheckpointStore.restore` takes the same
  parameter. `upgrade_checkpoints` therefore refuses such a step instead of writing it at 32
  bits.

### Removed

- `scripts/setup_env.py`. `setup.sh` runs the module above; inspect the layering with
  `python -m substrax.runtime.managed_env show --prefix SUBSTRAX --env-file .substrax.env
  --user-env .env --user-env .env.local`.

## [0.1.11] - 2026-09-17

### Changed

- Requires `jax>=0.11.1,<0.11.2` and the same for jaxlib and `jax[cuda12]`: jax 0.11.2 renamed
  `jax.experimental.hijax.HiPrimitive`, which flax 0.12.9 imports at module load, so a fresh
  environment resolving both fails on `import flax.nnx`. The cap lifts with the flax release
  that imports jax 0.11.2, which a test detects; the lock holds 0.11.1 and does not move.
- The format-2 checkpoint fixtures are generated, not committed: `scripts/make_format2_fixtures.py`
  writes them with substrax 0.1.5 in an isolated environment whose every package is the
  committed lock `scripts/format2_fixture_requirements.txt`, CI runs it before the tests, and
  the migration tests fail naming that command when the roots are missing.

## [0.1.10] - 2026-09-17

### Added

- Checkpoint format 3. A checkpoint is a step holding named items, the things a training
  loop owns (`model`, `optimizer`, `rng`, `data_iterator`, `extensions`), each an Orbax
  pytree item, beside one `CheckpointMetadata` record (format, format version, step, epoch,
  item names, library versions, producer, metrics, extra, creation time).
  On disk each item holds its pytree under a single `tree` node, so an item that is a bare
  array (the `rng` key) is accepted by the Orbax floor.
  `OrbaxCheckpointStore(directory, *, max_to_keep=5)` opens Orbax on first use, so nothing is
  created before the first save; `save(step, items, *, epoch, metrics, producer, extra,
  overwrite)` refuses an existing step unless `overwrite=True` and a step below the latest,
  raising `CheckpointNotWrittenError` with the step, the latest step and the reason;
  `restore(step, *, templates, legacy_layout)` returns a `Checkpoint` with every templated
  item placed on its template's device, raising `CheckpointNotFoundError` for a missing step
  and `UnsupportedCheckpointError` for a newer format; `read_metadata`, `best_step(metric,
  mode="min" | "max")` and `delete` (which raises for a missing step) complete the protocol.
- A migration registry. A format-2 checkpoint (substrax 0.1.5 to 0.1.9) is upgraded in
  memory on restore, its payload split into items by a `LegacyLayout`: the module-only
  layout (`MODULE_ONLY_FORMAT2`) by default, or the producer's own. `upgrade_checkpoints`
  and `python -m substrax.checkpoint upgrade SOURCE DESTINATION` rewrite a root in the
  current format into a new root, never in place. `tests/checkpoint/fixtures/format2` holds
  one checkpoint per producer layout, written by substrax 0.1.5 through
  `scripts/make_format2_fixtures.py`.
- `resolve_checkpoint_dir(checkpoint_dir, run_dir)`: an explicit directory, else the run
  directory's `checkpoints` subdirectory, created by nothing but the first save.
- CI runs `tests/checkpoint` against the Orbax floor, `orbax-checkpoint==0.11.33`, beside the
  locked version.

### Removed

- `ModelLike` and the Flax `TrainState` support (`create_train_state`, `save_train_state`,
  `restore_train_state`); the store is pytree-only, and a trainer writes its optimizer state
  as the `optimizer` item.
- `save(model, step, loss, physics_metadata=..., additional_metadata=...)`; the loss is
  `metrics={"loss": ...}` and the rest goes in `extra`, under keys that are not fields of
  the record.
- `restore(target_model, step, return_original_on_missing=..., restrict_to_nnx_module=...)`;
  a missing step raises `CheckpointNotFoundError`, and templates replace the target.
- `delete` no longer returns a boolean; a missing step raises.

## [0.1.9] - 2026-09-17

### Changed

- `substrax.optim.OptimizerConfig` refuses an `optimizer_type` it does not build and a
  `gradient_clip_norm` or `gradient_clip_value` that is not positive when it is constructed;
  the unknown type used to pass construction and fail only in `create_transformation`, and a
  zero or negative clip was accepted.

## [0.1.8] - 2026-09-17

### Added

- `substrax.rng`: `key_from(rng, *, streams, context)` takes a key from the first stream an
  `nnx.Rngs` holds, in the order given, or returns a key given directly, and raises
  `MissingRngStreamError` or `TypeError` instead of falling back to a default seed;
  `rngs_from_seed(seed, streams)` derives each stream from the seed and the stream's name, so
  adding or reordering streams leaves the others' keys unchanged; `split_key(key, num)` refuses
  `num` below one; `fold_in_name(key, name)` folds in the name's BLAKE2b digest, the same in
  every interpreter. The pytest plugin gains `rng_key` (a typed key from seed 42) and `rngs`
  (an `nnx.Rngs` from the same seed with `default`, `params`, `dropout` and `sample` streams).
  This is the home of artifex's `extract_rng_key`, DiffBio's `ensure_rngs` and `get_rng_key`
  and datarax's `create_rngs`, each removed in its own release.
- `substrax.optim`: `OptimizerConfig`, a frozen specification in optax's terms (`optimizer_type`
  among `adam`, `adamw`, `sgd`, `rmsprop`, `adagrad`, `lamb`, `radam` and `nadam`,
  `learning_rate` as a constant or an `optax.Schedule`, `b1`, `b2`, `eps`, `momentum`,
  `weight_decay`, `weight_decay_filter`, one clip field and `wrt`), which refuses a decay
  for an optimizer without decoupled decay, momentum for one without it, both clip fields,
  a string filter and a non-positive constant rate; `create_transformation` and
  `create_optimizer`, which pass a schedule as the base optimizer's learning rate and the
  filter as a static mask of Python booleans, so the optimizer state has one structure
  whatever the filter, and refuse a filter that selects no parameter; `EXCLUDE_BIAS_AND_NORM_SCALE`;
  `current_learning_rate`, the rate the last update applied, read on device through
  `optax.inject_hyperparams`. optax is a declared dependency (`optax>=0.2.8`) rather than a
  constraint. artifex's `OptimizerConfig` and `create_optimizer`, opifex's `OptimizationConfig`
  and DiffBio's `MiniBatchConfig` move onto this spec in their own releases.

## [0.1.7] - 2026-09-14

### Changed

- `substrax.spmd.create_data_parallel_sharding` is annotated to return the `NamedSharding` it
  builds, so callers read `.mesh` and `.spec` without a cast, and it builds that sharding
  through `substrax.mesh.create_named_sharding`.
- The numpy requirement allows numpy 2.5 (`numpy>=1.24,<2.6.0`), and the lock resolves 2.5.3.
- `substrax.spmd.place_batch_on_shards` documents that it places host batches outside `jax.jit`;
  inside a traced function its result is not placed on the sharding.

### Fixed

- `substrax.spmd.place_batch_on_shards` returned NumPy array leaves unplaced, so a host batch
  from a data loader stayed on the host. It could not assemble a global batch across
  processes either, because it put each leaf with `jax.device_put`. It now passes every
  array leaf, NumPy or `jax.Array`, to one `jax.make_array_from_process_local_data` call.
  On one process that call is a single batched `jax.device_put` instead of one transfer per
  leaf. On several processes each process passes the slice it loaded, and jax builds the
  global array.

### Removed

- The documentation's migration page. A name that moved into Substrax is recorded in the
  CHANGELOG of the package that removed it, which names its Substrax replacement. The runtime
  page now states that `JaxRuntime` applies no per-backend XLA flag presets.
- `substrax.devices.distribute_batch` and `DevicePlacement.distribute_batch`, which duplicated
  batch placement. Use `substrax.spmd.place_batch_on_shards(batch, sharding)`, which places the
  batch's array leaves and returns other leaves as they are.

## [0.1.6] - 2026-09-14

### Added

- `substrax.runtime` declares the settings a JAX process starts with and applies them where
  they still take effect. `JaxRuntime` holds the backends, CPU device count, 64-bit types,
  matmul precision, compilation cache directory, XLA flags and accelerator memory settings,
  and refuses invalid values. `runtime_environment` renders them as the variables jax and XLA
  read at start-up, using `XLA_CLIENT_MEM_FRACTION`, the name jaxlib reads, for the memory
  fraction. `apply_runtime` writes that environment before jax is imported. After the import
  it applies the device count, 64-bit types, matmul precision and cache directory through
  `jax.config`, and raises for platforms, XLA flags and memory settings, which jax reads only
  when its backends start. `merge_xla_flags` merges by flag name and raises on a conflicting
  value instead of letting the last one win. `resolve_test_runtime` chooses a test run's
  backend and emulated CPU devices, and `configure_entry_point_logging` sets up the root
  logger from an entry point without `force=True`.
- `substrax.artifacts.resolve_output_dir` chooses where a run writes its outputs: an explicit
  directory, then `$AVITAI_OUTPUT_DIR/<name>`, then a directory created once per process under
  the system temporary directory with `tempfile.mkdtemp`. It never defaults into the working
  tree, refuses a relative `AVITAI_OUTPUT_DIR` and a name that leaves the output directory, and
  creates the directory it returns.
- `substrax.testing`, installed with the new `testing` extra, holds shared test infrastructure.
  `run_python` runs code or a script in a fresh interpreter whose JAX settings the test
  chooses. It drops inherited `JAX_*` and `XLA_*` variables, and defaults to the CPU backend
  without preallocation. It returns a `ChildResult` with `check()` and `last_json()`.
  `cuda_is_visible` probes the CUDA backend in such a child. `restored_jax_config` sets back the
  global jax configuration a block changed. The opt-in plugin `substrax.testing.pytest_plugin`
  adds the `x64`, `devices` and `accelerator` markers, fails a test that changes jax's global
  configuration as jax's own `JaxTestCase` does, and fails a session left in x64 by a module at
  import.
- `substrax.testing.TraceCounter` counts how often a function's Python body runs, which under
  `jax.jit` and `nnx.jit` is once per trace. `expect(new_traces=n)` raises `RetraceError` unless
  exactly `n` traces happen inside its block. Each counter is independent, with no global
  registry to clear.
- `substrax.testing.run_example` runs one example in a fresh interpreter from the repository root,
  with `AVITAI_OUTPUT_DIR` set to a given directory. It runs the file as a script, or calls its
  `main()` and decodes the returned summary from JSON. A timeout raises `ExampleTimeoutError`.
  `discover_examples` lists example scripts, skipping names that start with `_`.
  `unavailable_reason` matches a failed run's standard error against messages that mean the
  example cannot run here. The pytest plugin gains an `output_dir` fixture.

### Fixed

- The module docstring of `substrax.mesh.rules` and the `spmd_train_step` example built their
  meshes with `jax.make_mesh` and no `axis_types`. From jax 0.11 that gives `Explicit` axes, under
  which the backward pass of a batch-sharded step raises. Both examples now use
  `DeviceMeshManager.create_device_mesh`, which builds `Auto` axes. A contract test fails on any
  `make_mesh(` call without `axis_types` in a docstring, the README or a docs page.

## [0.1.5] - 2026-09-09

### Fixed

- `OrbaxCheckpointStore.restore(target)` restores every array onto its target leaf's device
  placement and dtype. The template alone gave Orbax only the tree structure, so it fell back
  to the sharding file written at save time; a checkpoint saved on the second of two CPU
  devices then failed to restore in a process exposing one ("Device cpu:1 was not found in
  jax.local_devices()") even though the target lived on the available device. The per-leaf
  restore arguments are now built from the target. A target-free restore still comes back as
  stored. The two-device save / one-device restore is pinned in a fresh interpreter, with
  the template-free failure as its control; accelerator-to-CPU restoration has its own
  `gpu`-marked test.

## [0.1.4] - 2026-09-09

### Fixed

- `DeviceMeshManager.create_device_mesh` builds every axis as `AxisType.Auto` unless the new
  `axis_types` argument says otherwise, on both the `jax.make_mesh` path and the explicit-devices
  path. jax 0.11 made `jax.make_mesh` default to `Explicit` axes, under which the backward pass
  of any layer over a batch sharded along `data` raised `ShardingTypeError` ("Contracting
  dimensions are sharded"); the data-parallel helpers here leave that inference to XLA, which
  needs `Auto`. A one-device mesh now differentiates through a batch-sharded linear layer, and
  the explicit-axes failure is pinned as the control.

## [0.1.3] - 2026-09-09

### Added

- `WandbLogger` forwards keyword arguments it does not name to `wandb.init`, so a training
  callback can pass `mode="offline"` or `resume="allow"` without reaching for the SDK
  itself.
- `OrbaxCheckpointStore(max_to_keep=None)` keeps every checkpoint, the policy a callback
  that saves only on improvement needs when asked to keep them all.

## [0.1.2] - 2026-09-09

### Changed

- `OrbaxCheckpointStore.restore` without a target returns the payload as it was
  stored, arrays and plain leaves alike, instead of only the metadata: a checkpoint
  describes its own tree, so a consumer that validates structure itself (datarax's
  `set_state`) restores without a template whose list lengths would have to match.
- A checkpoint that cannot be read into the given target raises (`ValueError` for a tree
  mismatch) instead of being reported as missing.

## [0.1.1] - 2026-09-09

### Changed

- `OrbaxCheckpointStore` writes its payload with Orbax's `PyTreeSave` and reads it with
  `PyTreeRestore` instead of `StandardSave`/`StandardRestore`. `StandardSave` rejects
  every leaf that is not an array, so a dictionary carrying an iterator position, a
  sampler's repr or a typed PRNG key could not be saved; `PyTreeSave` round-trips
  arrays, typed keys and plain-Python leaves alike, still without pickle.
- `save` takes `loss` as an optional argument. A payload with no training loss, such as
  data-iterator state, records none, and `best_step` passes over checkpoints that do
  not carry the requested metric.

## [0.1.0] - 2026-09-08

The first release. Every module is the implementation one of the sibling packages
(calibrax, datarax, artifex, opifex) carried before, moved here with its tests and
refactored against the shared engineering standards; the siblings switch to these
modules in their next releases.

### Added

- `substrax.devices`: `DeviceInfo`, `DeviceKind` and `detect_devices()`;
  `DevicePlacement`, `HardwareType`, `BatchSizeRecommendation`, `place_on_device`,
  `distribute_batch` and `get_batch_size_recommendation` (from
  `datarax.distributed.device_placement`).
- `substrax.mesh`: `DeviceMeshManager` (from `datarax.distributed.device_mesh`);
  `MeshRules`, `data_parallel_rules`, `fsdp_rules`, `create_named_sharding` and
  `partition_spec_for_names` (from `datarax.distributed.sharding`); `ShardingConfig`,
  `ParallelismConfig`, `ShardingStrategy` and the data-parallel, FSDP, tensor-parallel,
  pipeline-parallel and multi-dimensional strategies (from `artifex.generative_models.scaling.sharding`).
- `substrax.spmd`: `create_data_parallel_sharding`, `place_batch_on_shards`,
  `place_nnx_state_on_shards`, `spmd_train_step` and `reduce_gradient_tree` (from
  `datarax.distributed.data_parallel`); the metric collectives `reduce_mean`,
  `reduce_sum`, `reduce_max`, `reduce_min`, `reduce_custom`, `reduce_mean_collective`,
  `reduce_sum_collective`, `all_gather` and `collect_from_devices` (from
  `datarax.distributed.metrics`).
- `substrax.checkpoint`: the `CheckpointStore` protocol and `OrbaxCheckpointStore`
  over `orbax.checkpoint.CheckpointManager` (from
  `opifex.core.training.components.checkpoint_store`); the on-disk layout is the one
  opifex 0.2 writes.
- `substrax.callbacks`: `TrainingCallback`, `BaseCallback`, `CallbackList` and
  `TrainerLike` (from `artifex.generative_models.training.callbacks.base`); `BestMetricTracker`,
  `PlateauMode` and `EarlyStopping` (from `opifex.core.training.callbacks`);
  `EarlyStoppingCallback` with `EarlyStoppingConfig` (from
  `artifex.generative_models.training.callbacks.early_stopping`), now composing `BestMetricTracker`.
- `substrax.tracking`: `Logger`, `ConsoleLogger`, `FileLogger`, `create_logger`,
  `WandbLogger` and `MLFlowLogger` (from `artifex.generative_models.utils.logging`).
  Weights & Biases, MLflow and matplotlib ship in the `wandb`, `mlflow` and `plots`
  extras and load when a logger is constructed; importing `substrax.tracking` imports
  none of them.
- Package scaffold shared with the sibling repositories: `setup.sh`, `activate.sh`,
  `scripts/setup_env.py`, the six CI workflows, the pre-commit gates (including the
  test suite as a commit hook), `scripts/derive_status.py --check` against the README,
  trusted publishing.

### Changed, relative to the sources

- `FileLogger` writes its metrics CSV in long form (`timestamp,step,name,value`), so a
  changing scalar set no longer produces rows that disagree with the header.
- `WandbLogger.log_text` HTML-escapes the text; logging on a finished W&B run raises
  `RuntimeError`.
- The blanket `except Exception` blocks around the W&B and MLflow SDK calls are gone;
  a missing `plots` extra is the one condition that is logged as a warning.
- `EarlyStoppingCallback` keeps its counters in a `BestMetricTracker` instead of its own
  improvement bookkeeping; `wait_count`, `best_score` and `should_stop` are unchanged.
- `MultiDimensionalStrategy` takes a `Mapping[str, ShardingStrategy]`.
- Every configuration dataclass is frozen, keyword-only and slotted.

### Not carried over

- `datarax.distributed.data_parallel.data_parallel_train_step` (`jax.pmap`) and the
  `lax` gradient collective: no consumer outside their own tests.
- `datarax.distributed.device_placement.prefetch_to_device`: built on datarax's
  prefetcher and stays in datarax.
- `artifex.generative_models.scaling.mesh_utils`: no consumer outside its own tests.
- `artifex`'s `ReduceLROnPlateau`: use `optax.contrib.reduce_on_plateau`.
- The logger methods' `**kwargs`, `create_logger(log_to_console=...)` (a no-op), the
  `console_log` parameters, `WandbLogger(resume=..., anonymous=...)` and the run-id
  file, and `MLFlowLogger.log_model` (which pickled arbitrary objects through
  `mlflow.pyfunc`): no caller in artifex, opifex or their examples.

[Unreleased]: https://github.com/avitai/substrax/compare/v0.1.57...HEAD
[0.1.57]: https://github.com/avitai/substrax/compare/v0.1.56...v0.1.57
[0.1.56]: https://github.com/avitai/substrax/compare/v0.1.55...v0.1.56
[0.1.55]: https://github.com/avitai/substrax/compare/v0.1.54...v0.1.55
[0.1.54]: https://github.com/avitai/substrax/compare/v0.1.53...v0.1.54
[0.1.53]: https://github.com/avitai/substrax/compare/v0.1.52...v0.1.53
[0.1.52]: https://github.com/avitai/substrax/compare/v0.1.51...v0.1.52
[0.1.51]: https://github.com/avitai/substrax/compare/v0.1.50...v0.1.51
[0.1.50]: https://github.com/avitai/substrax/compare/v0.1.49...v0.1.50
[0.1.49]: https://github.com/avitai/substrax/compare/v0.1.48...v0.1.49
[0.1.48]: https://github.com/avitai/substrax/compare/v0.1.47...v0.1.48
[0.1.47]: https://github.com/avitai/substrax/compare/v0.1.46...v0.1.47
[0.1.46]: https://github.com/avitai/substrax/compare/v0.1.45...v0.1.46
[0.1.45]: https://github.com/avitai/substrax/compare/v0.1.44...v0.1.45
[0.1.44]: https://github.com/avitai/substrax/compare/v0.1.43...v0.1.44
[0.1.43]: https://github.com/avitai/substrax/compare/v0.1.42...v0.1.43
[0.1.42]: https://github.com/avitai/substrax/compare/v0.1.41...v0.1.42
[0.1.41]: https://github.com/avitai/substrax/compare/v0.1.40...v0.1.41
[0.1.40]: https://github.com/avitai/substrax/compare/v0.1.39...v0.1.40
[0.1.39]: https://github.com/avitai/substrax/compare/v0.1.38...v0.1.39
[0.1.38]: https://github.com/avitai/substrax/compare/v0.1.37...v0.1.38
[0.1.37]: https://github.com/avitai/substrax/compare/v0.1.36...v0.1.37
[0.1.36]: https://github.com/avitai/substrax/compare/v0.1.35...v0.1.36
[0.1.35]: https://github.com/avitai/substrax/compare/v0.1.34...v0.1.35
[0.1.34]: https://github.com/avitai/substrax/compare/v0.1.33...v0.1.34
[0.1.33]: https://github.com/avitai/substrax/compare/v0.1.32...v0.1.33
[0.1.32]: https://github.com/avitai/substrax/compare/v0.1.31...v0.1.32
[0.1.31]: https://github.com/avitai/substrax/compare/v0.1.30...v0.1.31
[0.1.30]: https://github.com/avitai/substrax/compare/v0.1.29...v0.1.30
[0.1.29]: https://github.com/avitai/substrax/compare/v0.1.28...v0.1.29
[0.1.28]: https://github.com/avitai/substrax/compare/v0.1.27...v0.1.28
[0.1.27]: https://github.com/avitai/substrax/compare/v0.1.26...v0.1.27
[0.1.26]: https://github.com/avitai/substrax/compare/v0.1.25...v0.1.26
[0.1.25]: https://github.com/avitai/substrax/compare/v0.1.24...v0.1.25
[0.1.24]: https://github.com/avitai/substrax/compare/v0.1.23...v0.1.24
[0.1.23]: https://github.com/avitai/substrax/compare/v0.1.22...v0.1.23
[0.1.22]: https://github.com/avitai/substrax/compare/v0.1.21...v0.1.22
[0.1.21]: https://github.com/avitai/substrax/compare/v0.1.20...v0.1.21
[0.1.20]: https://github.com/avitai/substrax/compare/v0.1.19...v0.1.20
[0.1.19]: https://github.com/avitai/substrax/compare/v0.1.18...v0.1.19
[0.1.18]: https://github.com/avitai/substrax/compare/v0.1.17...v0.1.18
[0.1.17]: https://github.com/avitai/substrax/compare/v0.1.16...v0.1.17
[0.1.16]: https://github.com/avitai/substrax/compare/v0.1.15...v0.1.16
[0.1.15]: https://github.com/avitai/substrax/compare/v0.1.14...v0.1.15
[0.1.14]: https://github.com/avitai/substrax/compare/v0.1.13...v0.1.14
[0.1.13]: https://github.com/avitai/substrax/compare/v0.1.12...v0.1.13
[0.1.12]: https://github.com/avitai/substrax/compare/v0.1.11...v0.1.12
[0.1.11]: https://github.com/avitai/substrax/compare/v0.1.10...v0.1.11
[0.1.10]: https://github.com/avitai/substrax/compare/v0.1.9...v0.1.10
[0.1.9]: https://github.com/avitai/substrax/compare/v0.1.8...v0.1.9
[0.1.8]: https://github.com/avitai/substrax/compare/v0.1.7...v0.1.8
[0.1.7]: https://github.com/avitai/substrax/compare/v0.1.6...v0.1.7
[0.1.6]: https://github.com/avitai/substrax/compare/v0.1.5...v0.1.6
[0.1.5]: https://github.com/avitai/substrax/compare/v0.1.4...v0.1.5
[0.1.4]: https://github.com/avitai/substrax/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/avitai/substrax/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/avitai/substrax/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/avitai/substrax/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/avitai/substrax/releases/tag/v0.1.0
