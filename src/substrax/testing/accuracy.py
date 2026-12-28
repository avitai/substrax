"""Accept a computed result by its error in units of its dtype's rounding.

A test of numerical accuracy states its bound in the floating-point format's own unit, the unit
roundoff ``u``, scaled by a property of the problem and never of the method that produced the
result: no stopping tolerance, step count or operation count of the tested code appears in it.
These are LAPACK's test ratios (``TESTING/LIN`` in Reference-LAPACK):

* :func:`backward_error_ratio` is ``dget02``'s
  ``‖b - A x‖₁ / (‖A‖₁ ‖x‖₁ u)``, the normwise backward error of a solve in units of ``u``. It needs
  no exact solution.
* :func:`forward_error_ratio` is ``dget04``'s per-leaf infinity-norm ratio
  ``max_l ‖x_l - x_ref_l‖_∞ / (κ_l ‖x_ref_l‖_∞ u_l)``, the worst-case normwise forward error across
  output leaves against a solution known exactly or computed at higher precision, in units of each
  leaf's ``κ_l u_l``, with the condition number ``κ_l`` known from how the test problem was built.
* :func:`mixed_condition_number` is Gohberg and Koltracht's (1993) mixed condition number
  ``max(1, ‖|J_l(x)| |x|‖_∞ / ‖f_l(x)‖_∞)`` per output leaf, an upper bound on relative
  infinity-norm output error under componentwise input perturbations ``|Δx| ≤ u |x|`` evaluated in
  ``float64`` for a closed-form map ``f`` of one or more floating-point inputs, where each input
  element rounds relative to its own magnitude.

Both ratios are compared with :data:`THRESHOLD`, LAPACK's ``THRESH``. As in LAPACK, ``u`` is half
the machine epsilon (``INSTALL/dlamch.f``: ``EPS = EPSILON(ZERO) * 0.5``). On CUDA under XLA,
``float32`` division is lowered with ``-nvptx-prec-divf32=1``
(``openxla/xla@97b8433b3ed8``, ``xla/service/gpu/llvm_gpu_backend/nvptx_backend.cc:265-267``,
pinned by ``jax-v0.12.1``), emitting the PTX
instruction ``div.full.f32`` whose NVIDIA PTX ISA specification states a maximum error of 2 ULP
across the full range of inputs (since ``ulp(q) <= 2 u |q|`` for a normal quotient, 2 ULP yields a
relative error bound of ``4 u``; as an illustration on an RTX 4090 with JAX 0.12.1 over
``2,999,686`` random normal ``float32`` pairs, the measured maximum relative error was
``2.47 u``, ``2.05`` ULP). :func:`division_roundoff` returns this backend-aware division rounding
bound (``4 u`` for ``float32`` on CUDA, ``u`` for IEEE-754 ``cpu`` and CUDA
``float16``/``bfloat16``/``float64``), raising ``ValueError`` for unverified backends.

:func:`assert_ulp_against_reference` compares a result with a wider reference in units in the last
place of the result. ``chex.assert_trees_all_close_ulp`` alone does not: it compares in the common
type of its two arrays, so a float32 result one unit away from a float64 reference reads as about
5e8 units. The reference is first rounded once to the result's dtype.

The checks run on the host after the computation; nothing here is traced.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Final, overload

import chex
import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from numpy.typing import DTypeLike

from substrax.control_flow import check_batch_size, map_in_chunks
from substrax.math.safe import frexp
from substrax.typing import PyTree


__all__ = [
    "THRESHOLD",
    "assert_backward_error",
    "assert_error_against_baseline",
    "assert_forward_error",
    "assert_ulp_against_reference",
    "backward_error_ratio",
    "division_roundoff",
    "forward_error_ratio",
    "mixed_condition_number",
    "unit_roundoff",
]


THRESHOLD: Final = 30.0
"""LAPACK's ``THRESH`` for its linear-equation test ratios (``TESTING/dtest.in``).

No derivation of the value is published; LAPACK Working Note 41 says only that the scaled ratios
are O(1), typically below 10 or 100. One value serves every ratio here, so no test picks its own
and no per-dtype threshold is added.

In narrow floating-point formats, ``THRESHOLD * u`` is itself large: ``30 * 2^-8 ≈ 0.117``
(``0.117 * κ`` relative error) in ``bfloat16`` and ``30 * 2^-11 ≈ 0.0146`` (``0.0146 * κ``
relative error) in ``float16``. When a test must detect low-precision defects smaller than those
limits, prefer (1) inputs whose exact result is representable checked with
:func:`assert_ulp_against_reference` at ``max_ulp=0``, or (2) :func:`assert_error_against_baseline`
against an independent same-precision formula.
"""


def unit_roundoff(dtype: DTypeLike) -> float:
    """Return ``u``, half the machine epsilon of a floating-point or complex ``dtype``.

    For complex dtypes this returns the unit roundoff of the real component type
    (Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., section 3.6).

    Args:
        dtype: A real or complex floating-point dtype, including ``jax.numpy.bfloat16``.

    Returns:
        ``finfo(dtype).eps / 2``: 2^-24 for float32/complex64, 2^-53 for float64/complex128.

    Raises:
        TypeError: If ``dtype`` is not a real or complex floating-point type.
    """
    resolved = jnp.dtype(dtype)
    if not jnp.issubdtype(resolved, jnp.inexact):
        raise TypeError(f"unit roundoff is defined for floating-point dtypes, got {resolved}")
    return float(jnp.finfo(resolved).eps) / 2.0


def _detect_division_backend() -> str:
    """Detect the active JAX backend for :func:`division_roundoff`, separating CUDA from ROCm."""
    devices = jax.devices()
    if not devices:
        raise ValueError("no JAX devices available to determine a verified division backend")
    device = devices[0]
    platform = device.platform.lower()
    if platform == "cpu":
        return "cpu"
    if platform == "gpu":
        platform_version = str(getattr(device.client, "platform_version", "")).lower()
        if "cuda" in platform_version:
            return "cuda"
        return f"gpu ({platform_version or 'unknown'})"
    return platform


_VERIFIED_CUDA_DTYPES: Final = frozenset(
    {
        jnp.dtype(jnp.float16),
        jnp.dtype(jnp.bfloat16),
        jnp.dtype(jnp.float32),
        jnp.dtype(jnp.float64),
    }
)


def division_roundoff(dtype: DTypeLike, *, backend: str | None = None) -> float:
    """Return the relative rounding bound for real floating-point division on ``backend``.

    On CPU (IEEE 754-2019 §4.3), real floating-point division is correctly rounded
    (relative error ``<= u = finfo(dtype).eps / 2``). On CUDA under XLA (``openxla/xla`` commit
    ``97b8433b3ed8`` and its pinned ``llvm/llvm-project`` commit ``c03c4571b1b0`` in
    ``third_party/llvm/workspace.bzl`` for ``jax-v0.12.1``):

    * ``float32``: XLA passes ``-nvptx-prec-divf32=1``
      (``xla/service/gpu/llvm_gpu_backend/nvptx_backend.cc:265-267``, "Use div.full"),
      selecting PTX ``div.full.f32``
      (``llvm/lib/Target/NVPTX/NVPTXInstrInfo.td:1318-1333`` at ``c03c4571b1b0``).
      The NVIDIA PTX ISA specifies ``div.full.f32`` as at most 2 ULP across the full range;
      since ``ulp(q) <= 2 u |q|`` for any normal quotient ``q``, 2 ULP gives a relative error
      bound of ``4 u = 2^-22`` (illustration on RTX 4090, JAX 0.12.1: over ``2,999,686`` random
      normal ``float32`` pairs, measured maximum was ``2.47 u`` / ``2.05`` ULP).
    * ``float64``: LLVM NVPTX lowers ``fdiv double`` to PTX ``div.rn.f64``
      (``NVPTXInstrInfo.td:1281-1283`` at ``c03c4571b1b0``), which is IEEE 754 correctly rounded
      (``<= u``).
    * ``bfloat16``: XLA emits LLVM ``fdiv bfloat`` and LLVM NVPTX promotes ``ISD::FDIV`` on
      ``bf16`` to ``f32`` (``llvm/lib/Target/NVPTX/NVPTXISelLowering.cpp:1015-1025`` at
      ``c03c4571b1b0``),
      evaluating ``cvt.f32.bf16`` -> ``div.full.f32`` -> ``cvt.rn.bf16.f32``. Across all
      ``16,384`` ``bfloat16`` significand pairs (``p = 8``), the smallest relative distance from
      an exact quotient to a ``bfloat16`` rounding midpoint is ``8.4e-6`` (``2^-16.9``), with
      ``0`` pairs closer than ``4 u32 = 2^-22``, so rounding the ``div.full.f32`` quotient to
      ``bfloat16`` is provably correctly rounded (``<= u``) for every normal pair.
    * ``float16``: XLA emits LLVM ``fdiv half`` and LLVM NVPTX likewise promotes ``ISD::FDIV``
      on ``f16`` to ``f32`` (``NVPTXISelLowering.cpp:1015-1025`` at ``c03c4571b1b0``), evaluating
      ``cvt.f32.f16`` -> ``div.full.f32`` -> ``cvt.rn.f16.f32``. Across all ``1,048,576``
      ``float16`` significand pairs (``p = 11``), ``292`` pairs lie within ``2^-22`` of a
      ``float16`` midpoint (minimum gap ``1.2e-7 = 2^-22.95``). Exhaustive verification of all
      ``292`` critical significand pairs across every normal exponent pair (``196,516`` normal
      quotients on RTX 4090, JAX 0.12.1) recorded ``0`` violations of ``u`` and ``0`` mismatches
      against IEEE-754 host ``float16`` division (maximum relative error ``0.999023 u``), and
      these ``292`` pairs are pinned deterministically in the test suite.

    Backends whose division lowering has neither been cited nor measured (for example TPU or ROCm,
    or the ambiguous string ``"gpu"``) are rejected with ``ValueError`` rather than returning an
    unverified bound. Complex dtypes are rejected with ``TypeError`` because complex division
    incurs compound real/imaginary rounding beyond single real division.

    Args:
        dtype: A real floating-point dtype, including ``jax.numpy.bfloat16``.
        backend: Optional verified backend name (``"cpu"`` or ``"cuda"``). When ``None``,
            inspected from ``jax.devices()[0].platform`` and its client ``platform_version``.

    Returns:
        ``4 * unit_roundoff(dtype)`` for ``float32`` on CUDA, and ``unit_roundoff(dtype)`` for
        ``cpu`` and CUDA ``float16`` / ``bfloat16`` / ``float64``.

    Raises:
        TypeError: If ``dtype`` is not a real floating-point type (including integers and complex
            dtypes).
        ValueError: If ``backend`` (or the detected active backend) is not a verified backend
            (``"cpu"`` or ``"cuda"``), or if ``dtype`` is not verified on CUDA.
    """
    resolved = jnp.dtype(dtype)
    if not jnp.issubdtype(resolved, jnp.floating):
        raise TypeError(
            f"division_roundoff is defined for real floating-point dtypes, got {resolved}"
        )
    u = unit_roundoff(resolved)
    target_backend = _detect_division_backend() if backend is None else backend.lower()
    if target_backend == "cpu":
        return u
    if target_backend == "cuda":
        if resolved not in _VERIFIED_CUDA_DTYPES:
            raise ValueError(
                f"CUDA division rounding bound is only verified for float16, bfloat16, "
                f"float32, and float64, got {resolved}"
            )
        if resolved == jnp.float32:
            return 4.0 * u
        return u
    raise ValueError(
        f"division_roundoff has no verified error model for backend {target_backend!r}; "
        "supported verified backends are 'cpu' and 'cuda'"
    )


def _host_leaves(tree: PyTree) -> list[np.ndarray]:
    """The pytree's leaves as host arrays, each keeping its dtype; refuse a tree with none."""
    leaves = [np.asarray(leaf) for leaf in jax.tree.leaves(tree)]
    if not leaves:
        raise ValueError("an accuracy ratio needs at least one array, got an empty pytree")
    return leaves


def _ravel_float64(leaves: list[np.ndarray]) -> np.ndarray:
    """Flatten validated host leaves into one ``float64`` vector without JAX x64 truncation."""
    return np.concatenate([np.ravel(leaf) for leaf in leaves]).astype(np.float64)


def _check_result_leaf(leaf: np.ndarray) -> None:
    """Verify one result leaf is a non-empty real floating-point array."""
    if not jnp.issubdtype(leaf.dtype, jnp.floating):
        raise TypeError(f"an accuracy ratio needs floating-point leaves, got {leaf.dtype}")
    if leaf.size == 0:
        raise ValueError("an accuracy ratio needs non-empty array leaves, got a zero-size leaf")


def _working_dtype(tree: PyTree) -> np.dtype:
    """The floating-point dtype a result was computed in, verifying every leaf is non-empty float.

    ``np.result_type``, not ``jnp.result_type``: jax canonicalises dtypes to its x64 setting, so
    with x64 off it would round a float64 array to float32 before the ratio is taken.
    """
    leaves = _host_leaves(tree)
    for leaf in leaves:
        _check_result_leaf(leaf)
    return np.result_type(*[leaf.dtype for leaf in leaves])


def _check_paired_leaf(lx: np.ndarray, lref: np.ndarray) -> None:
    """Verify one ``(result, reference)`` leaf pair's dtypes, matching shape, and non-zero size."""
    _check_result_leaf(lx)
    if not (jnp.issubdtype(lref.dtype, jnp.floating) or jnp.issubdtype(lref.dtype, jnp.integer)):
        raise TypeError(
            "an accuracy check needs real floating-point or integer reference leaves, "
            f"got {lref.dtype}"
        )
    if lx.shape != lref.shape:
        raise ValueError(f"result and reference differ in shape: {lx.shape} and {lref.shape}")


def _paired_leaves(
    x: PyTree,
    reference: PyTree,
) -> tuple[object, list[np.ndarray], list[np.ndarray]]:
    """Validate a ``(result, reference)`` pytree pair and return its treedef and host leaves.

    Refuses empty pytrees, mismatched container structures, mismatched leaf shapes, and zero-size
    leaves with ``ValueError``, and refuses non-floating result leaves or reference leaves that are
    neither real floating-point nor integer with ``TypeError``.
    """
    x_leaves, x_treedef = jax.tree.flatten(x)
    ref_leaves, ref_treedef = jax.tree.flatten(reference)
    if not x_leaves or not ref_leaves:
        raise ValueError("an accuracy ratio needs at least one array, got an empty pytree")
    if x_treedef != ref_treedef:
        raise ValueError(
            f"result and reference differ in pytree structure: {x_treedef} and {ref_treedef}"
        )
    host_x = [np.asarray(leaf) for leaf in x_leaves]
    host_ref = [np.asarray(leaf) for leaf in ref_leaves]
    for lx, lref in zip(host_x, host_ref, strict=True):
        _check_paired_leaf(lx, lref)
    return x_treedef, host_x, host_ref


def _scaled_l1_norm(vector: np.ndarray) -> tuple[float, int]:
    """Return ``(‖ldexp(vector, -exp)‖₁, exp)`` so 1-norms near ``1e308`` never overflow."""
    max_abs = float(np.max(np.abs(vector)))
    if max_abs == 0.0:
        return 0.0, 0
    _, exp = math.frexp(max_abs)
    return float(np.sum(np.abs(np.ldexp(vector, -exp)))), exp


def backward_error_ratio(  # noqa: DOC503  # TypeError raised by _working_dtype and _paired_leaves
    apply_a: Callable[[PyTree], PyTree],
    x: PyTree,
    b: PyTree,
    *,
    norm_a: float,
) -> float:
    """Return ``‖b - A x‖₁ / (‖A‖₁ ‖x‖₁ u)``, LAPACK ``dget02``'s ratio.

    Args:
        apply_a: The operator, applied to ``x``'s structure and returning ``b``'s.
        x: The computed solution, a pytree of real floating-point arrays.
        b: The right-hand side, with the same pytree structure and leaf shapes ``apply_a``
            returns (real floating-point or integer leaves).
        norm_a: ``‖A‖₁``, from the test problem's construction or a dense norm. A matrix-free
            operator has no cheap norm, so the caller supplies it.

    Returns:
        The ratio (``nan`` if ``x`` or ``apply_a(x)`` contains non-finite values, or ``inf`` if a
        finite residual ratio overflows ``float64``). A backward-stable solve gives a value of order
        one.

    Raises:
        ValueError: If ``norm_a`` is not finite and positive, ``x``, ``apply_a(x)``, or ``b`` is
            empty or contains a zero-size leaf, ``apply_a(x)`` and ``b`` differ in pytree
            structure or leaf shapes, ``b`` is not finite, or ``x`` is zero.
        TypeError: If any leaf of ``x`` or ``apply_a(x)`` is not real floating-point, or any leaf
            of ``b`` is neither real floating-point nor integer.
    """
    if not math.isfinite(norm_a) or not norm_a > 0.0:
        raise ValueError(f"norm_a must be finite and positive, got {norm_a}")
    unit = unit_roundoff(_working_dtype(x))
    x_vector = _ravel_float64(_host_leaves(x))
    _, host_ax, host_b = _paired_leaves(apply_a(x), b)
    b_vector = _ravel_float64(host_b)
    if not np.all(np.isfinite(b_vector)):
        raise ValueError("the backward error requires a finite right-hand side")
    if not np.all(np.isfinite(x_vector)):
        return float("nan")
    ax_vector = _ravel_float64(host_ax)
    if not np.all(np.isfinite(ax_vector)):
        return float("nan")
    x_mant_l1, exp_x = _scaled_l1_norm(x_vector)
    if x_mant_l1 == 0.0:
        raise ValueError("the backward error is undefined for a zero solution")
    max_ba = max(float(np.max(np.abs(b_vector))), float(np.max(np.abs(ax_vector))))
    if max_ba == 0.0:
        return 0.0
    _, exp_r = math.frexp(max_ba)
    res_scaled = np.ldexp(b_vector, -exp_r) - np.ldexp(ax_vector, -exp_r)
    res_mant_l1, exp_res = _scaled_l1_norm(res_scaled)
    if res_mant_l1 == 0.0:
        return 0.0
    mant_a, exp_a = math.frexp(norm_a)
    mant_u, exp_u = math.frexp(unit)
    mant_ratio = ((res_mant_l1 / mant_a) / x_mant_l1) / mant_u
    try:
        return math.ldexp(mant_ratio, (exp_r + exp_res) - (exp_x + exp_a + exp_u))
    except OverflowError:
        return float("inf")


def _validate_condition_scalar(value: object) -> float:
    """Validate one scalar condition number ``κ ≥ 1`` and return it as a ``float``."""
    if isinstance(value, bool):
        raise TypeError("a condition number must be a real number, got bool")
    arr = np.asarray(value)
    if arr.ndim != 0 or not (
        np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)
    ):
        raise TypeError(f"a condition number leaf must be a real scalar, got {type(value)}")
    scalar = float(arr)
    if not math.isfinite(scalar) or not scalar >= 1.0:
        raise ValueError(f"a condition number must be finite and at least 1, got {scalar}")
    return scalar


def _resolve_leaf_conditions(
    condition: float | PyTree,
    treedef: object,
    num_leaves: int,
) -> list[float]:
    """Resolve a scalar or pytree ``condition`` into one validated ``float`` per leaf."""
    if isinstance(condition, int | float | np.number) or (
        isinstance(condition, jax.Array | np.ndarray) and np.asarray(condition).ndim == 0
    ):
        return [_validate_condition_scalar(condition)] * num_leaves
    cond_leaves, cond_treedef = jax.tree.flatten(condition)
    if cond_treedef != treedef:
        raise ValueError(
            f"condition pytree structure {cond_treedef} does not match result structure {treedef}"
        )
    return [_validate_condition_scalar(leaf) for leaf in cond_leaves]


def _validate_forward_leaves(
    x: PyTree,
    reference: PyTree,
) -> tuple[object, list[np.ndarray], list[np.ndarray]]:
    """Validate a ``(result, reference)`` pair and return host arrays with ``float64`` reference."""
    treedef, host_x, host_ref = _paired_leaves(x, reference)
    ref_64_leaves = [lref.astype(np.float64) for lref in host_ref]
    if any(not np.all(np.isfinite(lref_64)) for lref_64 in ref_64_leaves):
        raise ValueError("the forward error requires a finite reference")
    if not any(float(np.max(np.abs(lref_64))) > 0.0 for lref_64 in ref_64_leaves):
        raise ValueError(
            "the relative forward error is undefined when every reference leaf is zero; bound "
            "the absolute error by the problem's scale instead"
        )
    return treedef, host_x, ref_64_leaves


def _leaf_forward_ratio(lx: np.ndarray, lref_64: np.ndarray, cond: float) -> float:
    """Compute ``‖lx - lref‖_∞ / (cond ‖lref‖_∞ u_leaf)`` without intermediate overflow."""
    unit = unit_roundoff(lx.dtype)
    lx_64 = lx.astype(np.float64)
    ref_norm = float(np.max(np.abs(lref_64)))
    x_norm = float(np.max(np.abs(lx_64)))
    if ref_norm == 0.0:
        return 0.0 if x_norm == 0.0 else 1.0 / unit
    _, exp_max = math.frexp(max(x_norm, ref_norm))
    diff_scaled = float(np.max(np.abs(np.ldexp(lx_64, -exp_max) - np.ldexp(lref_64, -exp_max))))
    if diff_scaled == 0.0:
        return 0.0
    mant_ref, exp_ref = math.frexp(ref_norm)
    mant_c, exp_c = math.frexp(cond)
    mant_u, exp_u = math.frexp(unit)
    mant_ratio = ((diff_scaled / mant_ref) / mant_c) / mant_u
    try:
        return math.ldexp(mant_ratio, exp_max - (exp_ref + exp_c + exp_u))
    except OverflowError:
        return float("inf")


def forward_error_ratio(  # noqa: DOC502  # raised by _validate_forward_leaves and _resolve_leaf_conditions
    x: PyTree, x_ref: PyTree, *, condition: float | PyTree
) -> float:
    """Return ``max_l ‖x_l - x_ref_l‖_∞ / (κ_l ‖x_ref_l‖_∞ u_l)``, LAPACK ``dget04``'s ratio.

    Adapts Reference-LAPACK ``TESTING/LIN/dget04.f`` (lines 147-172) from multiple right-hand-side
    columns to pytree leaves (with ``κ_l = 1 / RCOND``):

    * **Across pytree leaves:** evaluates each leaf independently using that leaf's own
      :func:`unit_roundoff` ``u_l`` and condition ``κ_l``, then takes the maximum across leaves so
      a large-magnitude leaf never masks a small-magnitude leaf and a ``float32`` leaf beside a
      ``float64`` leaf is judged at ``float32`` roundoff. An all-zero reference leaf beside at least
      one non-zero reference leaf contributes ``0.0`` when ``x_l`` is identically zero and
      ``1 / u_l`` otherwise (``dget04.f``, lines 162-166); a reference pytree where every leaf is
      zero is refused with ``ValueError``.
    * **Within one array leaf:** scores the entire leaf (regardless of array rank, including 2-D
      matrices and higher-rank tensors, without splitting 2-D columns) as one infinity-norm block
      ``‖x_l - x_ref_l‖_∞ / ‖x_ref_l‖_∞`` paired with one scalar ``κ_l``. A single bad element is
      not averaged down by the leaf's length, while entries or columns within the same leaf that are
      much smaller than ``‖x_ref_l‖_∞`` are measured relative to ``‖x_ref_l‖_∞`` (place quantities
      of disparate scales in separate pytree leaves when each requires its own relative scale).

    Args:
        x: The computed result, a pytree of floating-point arrays in their working precision.
        x_ref: The exact or higher-precision solution, with the same pytree container structure and
            per-leaf shapes.
        condition: Either a scalar condition number ``κ ≥ 1`` broadcast across all leaves, or a
            pytree of scalar condition numbers ``κ_l ≥ 1`` matching ``x``'s structure (as returned
            by :func:`mixed_condition_number`). For an invertible linear system
            ``κ(A) = ‖A‖ ‖A⁻¹‖ ≥ 1``, a computed value can fall slightly below ``1`` only by
            rounding (whereas a value well below ``1`` indicates an error in computing ``κ(A)``);
            for a general nonlinear or constant map ``f(x)``, the differential sensitivity can
            legitimately lie in ``[0, 1)``, and :func:`mixed_condition_number` floors at ``1.0``
            because rounding the output itself contributes ``O(u)`` error.

    Returns:
        The maximum per-leaf ratio (``nan`` if any leaf of ``x`` contains non-finite values, or
        ``inf`` if a finite error ratio overflows ``float64``). A result at the dtype's limit for
        the problem gives a value of order one. In narrow formats, comparing this ratio against
        :data:`THRESHOLD` accepts up to ``0.117 * κ`` relative error in ``bfloat16`` and
        ``0.0146 * κ`` in ``float16``; use :func:`assert_ulp_against_reference` (``max_ulp=0`` on
        exact inputs) or :func:`assert_error_against_baseline` to catch smaller defects.

    Raises:
        ValueError: If any ``condition`` is not finite or ``< 1``, either pytree is empty, pytree
            container structures or leaf shapes differ, any leaf is zero-size, any reference leaf
            is not finite, or every reference leaf is zero.
        TypeError: If any leaf of ``x`` is not real floating-point, any leaf of ``x_ref`` is
            neither real floating-point nor integer, or ``condition`` is not numeric.
    """
    x_treedef, host_x, ref_64_leaves = _validate_forward_leaves(x, x_ref)
    conds = _resolve_leaf_conditions(condition, x_treedef, len(host_x))
    for lx in host_x:
        if not np.all(np.isfinite(lx)):
            return float("nan")
    return max(
        _leaf_forward_ratio(lx, lref_64, cond)
        for lx, lref_64, cond in zip(host_x, ref_64_leaves, conds, strict=True)
    )


def _ravel_float64_inputs(
    inputs: tuple[PyTree, ...],
) -> tuple[jax.Array, Callable[[jax.Array], tuple[PyTree, ...]]]:
    """Validate floating-point input leaves and ravel them into one ``float64`` vector."""
    if not inputs:
        raise ValueError("mixed_condition_number needs at least one input pytree")
    for arg in inputs:
        _working_dtype(arg)
    inputs_64 = jax.tree.map(lambda leaf: jnp.asarray(np.asarray(leaf, dtype=np.float64)), inputs)
    return ravel_pytree(inputs_64)


def _validate_float64_outputs(out_eager: PyTree) -> tuple[list[np.ndarray], object]:
    """Validate that ``out_eager`` is a non-empty finite ``float64`` pytree not all zero."""
    raw_leaves, out_treedef = jax.tree.flatten(out_eager)
    if not raw_leaves:
        raise ValueError("an accuracy ratio needs at least one array, got an empty pytree")
    host_leaves: list[np.ndarray] = []
    has_nonzero_out = False
    for raw in raw_leaves:
        arr = np.asarray(raw)
        _check_result_leaf(arr)
        if arr.dtype != np.float64:
            raise TypeError(
                "mixed_condition_number requires fn to preserve float64 precision under "
                f"jax.enable_x64(True), got output leaf dtype {arr.dtype}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("the mixed condition number requires finite inputs and values")
        if float(np.max(np.abs(arr))) > 0.0:
            has_nonzero_out = True
        host_leaves.append(arr)
    if not has_nonzero_out:
        raise ValueError(
            "the mixed condition number is undefined when every output leaf is zero; bound the "
            "absolute error by the problem's scale instead"
        )
    return host_leaves, out_treedef


def _leaf_mixed_kappas_from_rows(
    out_leaves: list[np.ndarray],
    row_has_nonzero: np.ndarray,
    row_mant: np.ndarray,
    row_exp: np.ndarray,
) -> list[float]:
    """Combine per-row ``(mantissa, exponent)`` sums into per-leaf mixed condition numbers."""
    kappas: list[float] = []
    offset = 0
    for leaf in out_leaves:
        end = offset + leaf.size
        nz = row_has_nonzero[offset:end]
        mant_slice = row_mant[offset:end]
        exp_slice = row_exp[offset:end]
        offset = end
        y_norm = float(np.max(np.abs(leaf)))
        if not bool(np.any(nz)):
            kappas.append(1.0)
            continue
        if y_norm == 0.0:
            raise ValueError(
                "the mixed condition number is infinite at a zero output leaf with non-zero "
                "input sensitivity; bound the absolute error on that leaf instead"
            )
        norm_m, norm_e = np.frexp(mant_slice[nz])
        total_exp = exp_slice[nz].astype(np.int64) + norm_e.astype(np.int64)
        max_exp = int(np.max(total_exp))
        prod_mant = float(np.max(norm_m[total_exp == max_exp]))
        mant_y, exp_y = math.frexp(y_norm)
        try:
            ratio = math.ldexp(prod_mant / mant_y, max_exp - exp_y)
        except OverflowError as error:
            raise ValueError("the mixed condition number overflowed float64") from error
        kappas.append(ratio if ratio >= 1.0 else 1.0)
    return kappas


@overload
def mixed_condition_number(
    fn: Callable[..., jax.Array | np.ndarray],
    *inputs: PyTree,
    batch_size: int | None = None,
) -> float: ...  # pragma: no cover


@overload
def mixed_condition_number(
    fn: Callable[..., PyTree],
    *inputs: PyTree,
    batch_size: int | None = None,
) -> PyTree: ...  # pragma: no cover


def mixed_condition_number(  # noqa: DOC503  # TypeError raised by _validate_float64_outputs
    fn: Callable[..., PyTree],
    *inputs: PyTree,
    batch_size: int | None = None,
) -> float | PyTree:
    """Return ``max(1, ‖|J_l(x)| |x|‖_∞ / ‖f_l(x)‖_∞)`` per output leaf in ``float64``.

    Computes Gohberg and Koltracht's (1993) mixed condition number per output leaf, the tight
    first-order upper bound on each leaf's relative infinity-norm output perturbation under
    componentwise input perturbations ``|Δx| ≤ u |x|``, paired directly with
    :func:`forward_error_ratio` (LAPACK ``dget04``). Returns a plain ``float`` when ``fn(*inputs)``
    is a single array leaf, and a matching pytree of ``float`` values when ``fn(*inputs)`` returns a
    container pytree, so disparate output-leaf scales never mask a sensitive small leaf.

    Pass the reference formula for the quantity as ``fn`` where one exists rather than the
    implementation under test, so a defect in the implementation's derivative cannot widen its own
    bound. This number conditions the mathematical map with respect to its inputs and does not
    bound rounding inside an evaluation that cancels internally (for example, ``(x + y) - y`` has
    ``κ = 1``), so a failing :func:`assert_forward_error` with this ``κ`` flags an unstable
    formula as well as a wrong one.

    Differentiates across every leaf of ``inputs`` inside a scoped ``jax.enable_x64(True)``
    context using :func:`jax.vjp` and :func:`~substrax.control_flow.map_in_chunks` (refusing
    reverse-mode dead-branch ``NaN`` Jacobians consistently regardless of output dimension, and
    refusing functions that downcast outputs below ``float64``), reducing each row's
    overflow-safe ``frexp``-scaled ``∑_j |J_ij| |x_j|`` inside XLA without materializing the dense
    Jacobian on the host.

    Args:
        fn: Differentiable ``float64``-preserving reference map taking ``*inputs`` and returning a
            pytree of floating-point arrays.
        *inputs: One or more input pytrees at which to evaluate ``fn`` and its Jacobian.
        batch_size: Optional chunk size of output rows evaluated per ``jax.lax.map`` step to cap
            device memory on large outputs; ``None`` maps all rows in a single ``jax.vmap``.

    Returns:
        A ``float`` (for a single-array return) or a matching pytree of ``float`` mixed condition
        numbers, each clamped below at ``1.0`` for :func:`forward_error_ratio` (an all-zero output
        leaf beside non-zero output leaves receives ``1.0`` when its first-order input sensitivity
        ``‖|J_l(x)| |x|‖_∞`` is zero).

    Raises:
        ValueError: If no inputs are given, ``batch_size`` is less than 1, any input or output
            pytree or leaf is empty, any input, value, or Jacobian entry is not finite, every
            output leaf of ``fn(*inputs)`` is zero, or an output leaf is zero with
            ``‖|J_l(x)| |x|‖_∞ > 0`` (infinite relative condition).
        TypeError: If ``batch_size`` is a ``bool`` or not an integer, if any input or output leaf
            is not floating-point, or if ``fn`` downcasts an output leaf below ``float64`` under
            ``jax.enable_x64(True)``.
    """
    batch_size = check_batch_size(batch_size)
    with jax.enable_x64(True):
        x_flat, unpack = _ravel_float64_inputs(inputs)
        x_np = np.asarray(x_flat, dtype=np.float64)
        if not np.all(np.isfinite(x_np)):
            raise ValueError("the mixed condition number requires finite inputs and values")
        out_eager = fn(*unpack(x_flat))
        out_leaves, out_treedef = _validate_float64_outputs(out_eager)

        def flat_fn(vector: jax.Array) -> jax.Array:
            flat_out, _ = ravel_pytree(fn(*unpack(vector)))
            return flat_out

        y_size = sum(leaf.size for leaf in out_leaves)

        def _reduce_rows(
            x_vec: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            _, pullback = jax.vjp(flat_fn, x_vec)
            x_mant, x_exp = frexp(jnp.abs(x_vec))
            zero_f = jnp.asarray(0.0, dtype=jnp.float64)
            min_exp = jnp.asarray(-10000, dtype=x_exp.dtype)
            lo_shift = jnp.asarray(-1075, dtype=x_exp.dtype)
            hi_shift = jnp.asarray(0, dtype=x_exp.dtype)

            def row_terms(index: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
                (row,) = pullback(jax.nn.one_hot(index, y_size, dtype=jnp.float64))
                row_finite = jnp.all(jnp.isfinite(row))
                abs_row = jnp.where(row_finite, jnp.abs(row), zero_f)
                j_mant, j_exp = frexp(abs_row)
                term_mant = j_mant * x_mant
                nonzero = term_mant > zero_f
                term_exp = j_exp + x_exp
                max_exp = jnp.max(jnp.where(nonzero, term_exp, min_exp))
                shifts = jnp.clip(term_exp - max_exp, lo_shift, hi_shift)
                scaled = jnp.where(nonzero, jnp.ldexp(term_mant, shifts), zero_f)
                return row_finite, jnp.any(nonzero), jnp.sum(scaled), max_exp

            return map_in_chunks(row_terms, jnp.arange(y_size), batch_size)

        row_finite_d, row_nonzero_d, row_mant_d, row_exp_d = jax.jit(_reduce_rows)(x_flat)
        row_finite_np = np.asarray(row_finite_d, dtype=np.bool_)
        if not bool(np.all(row_finite_np)):
            raise ValueError("the mixed condition number requires a finite Jacobian")
        row_nonzero_np = np.asarray(row_nonzero_d, dtype=np.bool_)
        row_mant_np = np.asarray(row_mant_d, dtype=np.float64)
        row_exp_np = np.asarray(row_exp_d, dtype=np.int64)

    kappas = _leaf_mixed_kappas_from_rows(out_leaves, row_nonzero_np, row_mant_np, row_exp_np)
    return jax.tree.unflatten(out_treedef, kappas)


def _format_range(values: list[float], fmt: str) -> str:
    """Format one value or a ``min..max`` span when leaves carry distinct values."""
    low, high = min(values), max(values)
    if low == high:
        return format(low, fmt)
    return f"{format(low, fmt)}..{format(high, fmt)}"


def _refusal(
    kind: str, what: str, ratio: float, threshold: float, unit_text: str, extra: str
) -> str:
    """The message for a non-finite ratio, an overflowed ratio, or one reaching its threshold."""
    if math.isnan(ratio):
        return (
            f"{what}: {kind} is not finite ({ratio}) because the computed result contains "
            f"non-finite values (u = {unit_text}{extra})."
        )
    if math.isinf(ratio):
        return (
            f"{what}: {kind} overflowed float64 ({ratio}), above the threshold {threshold:g} "
            f"(u = {unit_text}{extra})."
        )
    return (
        f"{what}: {kind} is {ratio:.3g} in its units, above the threshold {threshold:g} "
        f"(u = {unit_text}{extra}). The threshold is LAPACK's THRESH; a larger ratio means the "
        "result is less accurate than its dtype allows for this problem."
    )


def assert_backward_error(
    apply_a: Callable[[PyTree], PyTree],
    x: PyTree,
    b: PyTree,
    *,
    norm_a: float,
    what: str,
    threshold: float = THRESHOLD,
) -> None:
    """Assert :func:`backward_error_ratio` is below ``threshold``.

    Args:
        apply_a: The operator.
        x: The computed solution.
        b: The right-hand side.
        norm_a: ``‖A‖₁``.
        what: Name of the checked result, for the message.
        threshold: The acceptance threshold; LAPACK's by default.

    Raises:
        AssertionError: If the ratio is non-finite or reaches ``threshold``.
    """
    ratio = backward_error_ratio(apply_a, x, b, norm_a=norm_a)
    if not ratio < threshold:
        unit_text = f"{unit_roundoff(_working_dtype(x)):.3g}"
        raise AssertionError(_refusal("backward error", what, ratio, threshold, unit_text, ""))


def assert_forward_error(
    x: PyTree,
    x_ref: PyTree,
    *,
    condition: float | PyTree,
    what: str,
    threshold: float = THRESHOLD,
) -> None:
    """Assert :func:`forward_error_ratio` is below ``threshold``.

    In narrow formats, :data:`THRESHOLD` (``30``) permits up to ``0.117 * κ`` relative error in
    ``bfloat16`` and ``0.0146 * κ`` in ``float16``. Prefer :func:`assert_ulp_against_reference`
    with ``max_ulp=0`` on exact representable inputs, or :func:`assert_error_against_baseline`
    when no exact input is available.

    Args:
        x: The computed result.
        x_ref: The exact or higher-precision solution.
        condition: Scalar or per-leaf condition number matching ``x``.
        what: Name of the checked result, for the message.
        threshold: The acceptance threshold; LAPACK's by default.

    Raises:
        AssertionError: If the ratio is non-finite or reaches ``threshold``.
    """
    ratio = forward_error_ratio(x, x_ref, condition=condition)
    if not ratio < threshold:
        x_leaves, x_treedef = jax.tree.flatten(x)
        units = [unit_roundoff(np.asarray(leaf).dtype) for leaf in x_leaves]
        conds = _resolve_leaf_conditions(condition, x_treedef, len(x_leaves))
        unit_text = _format_range(units, ".3g")
        extra = f", condition {_format_range(conds, 'g')}"
        raise AssertionError(_refusal("forward error", what, ratio, threshold, unit_text, extra))


def _validate_baseline_factor(factor: object) -> float:
    """Validate the required positive finite baseline error multiplier."""
    if isinstance(factor, bool) or not isinstance(factor, int | float | np.number):
        raise TypeError(f"factor must be a positive finite real number, got {type(factor)}")
    val = float(factor)
    if not math.isfinite(val) or not val > 0.0:
        raise ValueError(f"factor must be finite and positive, got {val}")
    return val


def _check_baseline_leaf(
    idx: int,
    lx: np.ndarray,
    lb: np.ndarray,
    lref_64: np.ndarray,
    mult: float,
    what: str,
) -> None:
    """Validate one ``(result, baseline, reference)`` leaf triple against the baseline bound."""
    if lx.dtype != lb.dtype:
        raise TypeError(f"baseline leaf {idx} must match result dtype {lx.dtype}, got {lb.dtype}")
    if not np.all(np.isfinite(lx)):
        raise AssertionError(f"{what}: result leaf {idx} contains non-finite values")
    if not np.all(np.isfinite(lb)):
        raise AssertionError(f"{what}: baseline leaf {idx} contains non-finite values")
    rx = _leaf_forward_ratio(lx, lref_64, 1.0)
    rb = _leaf_forward_ratio(lb, lref_64, 1.0)
    limit = mult * max(rb, 1.0)
    if not rx <= limit:
        unit_text = f"{unit_roundoff(lx.dtype):.3g}"
        raise AssertionError(
            f"{what}: leaf {idx} forward error ratio {rx:.3g} exceeds "
            f"{mult:g} * max(baseline {rb:.3g}, 1) = {limit:.3g} (u = {unit_text})."
        )


def assert_error_against_baseline(  # noqa: DOC502  # raised by validators and _check_baseline_leaf
    x: PyTree,
    baseline: PyTree,
    reference: PyTree,
    *,
    factor: float,
    what: str,
) -> None:
    """Assert each leaf's error against ``reference`` stays within ``factor`` of ``baseline``'s.

    Checks per leaf in :func:`forward_error_ratio` units (``condition=1.0``, i.e. multiples of
    that leaf's unit roundoff ``u``):

    ``forward_error_ratio(x_l, ref_l, condition=1.0) <= factor * max(base_ratio_l, 1.0)``
    where ``base_ratio_l = forward_error_ratio(baseline_l, ref_l, condition=1.0)``.

    This adapts PyTorch's ``_check_equal`` (``max(1e-5, fudge * reference_error)``) to
    scale-invariant roundoff units by replacing the fixed ``1e-5`` floor with ``1.0`` (one
    rounding unit ``u``), so a baseline that happens to round exactly does not demand an exact
    result. ``factor`` is required with no default because published test suites choose different
    un-derived factors (FlashAttention uses ``2``; PyTorch Dynamo's ``same`` uses ``3`` for
    ``float16`` and ``bfloat16``).

    Supply ``baseline`` from an independent formula evaluated in the same working dtype as ``x``,
    never from the implementation under test. A baseline that carries the same defect makes the
    check pass (for example, summing ``1024`` copies of ``0.3`` in a ``bfloat16`` carry stops at
    ``128`` instead of about ``308``, and that result is accepted when the baseline was accumulated
    the same way). Prefer exact representable inputs with :func:`assert_ulp_against_reference`
    (``max_ulp=0``) when available; random inputs can hide an accumulation defect even under a
    baseline check, so choose inputs built to expose it.

    Args:
        x: Computed result, a pytree of floating-point arrays.
        baseline: Independent same-precision baseline with the same pytree structure, shapes, and
            per-leaf dtypes as ``x``.
        reference: Exact or higher-precision reference with the same pytree structure and shapes.
        factor: Required positive finite multiplier on ``max(baseline_ratio, 1.0)``.
        what: Name of the checked result, for the message.

    Raises:
        TypeError: If ``factor`` is not numeric, any leaf of ``x`` or ``baseline`` is not real
            floating-point, any leaf of ``reference`` is neither real floating-point nor integer,
            or a leaf of ``x`` and ``baseline`` differ in dtype.
        ValueError: If ``factor`` is non-finite or non-positive, any pytree is empty, pytree
            structures or leaf shapes differ, any leaf is zero-size, or ``reference`` is non-finite
            or all zero.
        AssertionError: If any leaf of ``x`` or ``baseline`` is non-finite or exceeds the baseline
            bound.
    """
    mult = _validate_baseline_factor(factor)
    _, host_x, ref_64_leaves = _validate_forward_leaves(x, reference)
    _, host_base, _ = _validate_forward_leaves(baseline, reference)
    for idx, (lx, lb, lref_64) in enumerate(zip(host_x, host_base, ref_64_leaves, strict=True)):
        _check_baseline_leaf(idx, lx, lb, lref_64, mult, what)


def assert_ulp_against_reference(  # noqa: DOC503  # TypeError raised by _paired_leaves
    x: PyTree, reference: PyTree, *, max_ulp: int, what: str
) -> None:
    """Assert ``x`` is within ``max_ulp`` units in its last place of a wider ``reference``.

    The reference is rounded once to each leaf's dtype, an error of at most half a unit, before
    ``chex.assert_trees_all_close_ulp`` counts the units, so the count is in the result's units and
    not in the reference's. When a wider finite reference overflows the target dtype (for example
    ``1e39`` in ``float32``), ``±inf`` is the IEEE-754 rounded target value and compares at ``0``
    ULP, matching ``numpy.testing.assert_array_max_ulp``.

    Args:
        x: The computed result, a pytree of real floating-point arrays.
        reference: An exact or higher-precision value with the same structure and shapes (real
            floating-point or integer leaves).
        max_ulp: The largest distance allowed, in units in the last place of ``x``.
        what: Name of the checked result, for the message.

    Raises:
        TypeError: If any leaf of ``x`` is not real floating-point, or any leaf of ``reference`` is
            neither real floating-point nor integer.
        ValueError: If either pytree is empty, pytree structures or per-leaf shapes differ, any
            leaf is zero-size, or ``reference`` contains ``NaN`` values.
        AssertionError: If ``x`` contains ``NaN`` values or any element is farther than
            ``max_ulp`` (including non-matching infinities).
    """
    x_treedef, host_x, host_ref = _paired_leaves(x, reference)
    if any(bool(np.any(np.isnan(leaf))) for leaf in host_ref):
        raise ValueError("the ULP comparison requires a non-NaN reference")
    if any(bool(np.any(np.isnan(leaf))) for leaf in host_x):
        raise AssertionError(f"{what}: result contains NaN values")
    # Pass at least 1-D arrays to chex: chex views widened bfloat16 leaves as int16, which NumPy
    # refuses on 0-D scalars (google-deepmind/chex#475).
    x_1d = jax.tree.unflatten(x_treedef, [np.atleast_1d(lx) for lx in host_x])
    with np.errstate(over="ignore"):
        rounded_1d = jax.tree.unflatten(
            x_treedef,
            [
                np.atleast_1d(np.asarray(lref, dtype=lx.dtype))
                for lx, lref in zip(host_x, host_ref, strict=True)
            ],
        )
    try:
        chex.assert_trees_all_close_ulp(x_1d, rounded_1d, maxulp=max_ulp)
    except AssertionError as error:
        raise AssertionError(f"{what}: {error}") from error
