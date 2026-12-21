"""Tangent guards for implicitly differentiated iterative, root, and linear solves."""

from __future__ import annotations

import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike


def _validate_converged_flag(is_converged: ArrayLike) -> jax.Array:
    """Require ``is_converged`` to be a 0-D boolean array at trace time."""
    if isinstance(is_converged, bool):
        return jnp.asarray(is_converged, dtype=jnp.bool_)
    flag = is_converged if isinstance(is_converged, jax.Array) else jnp.asarray(is_converged)
    if flag.dtype != jnp.bool_:
        raise TypeError(f"is_converged must be a boolean scalar array, got dtype {flag.dtype}")
    if flag.ndim != 0:
        raise ValueError(
            f"is_converged must be a scalar (0-D) boolean flag, got shape {flag.shape}; "
            "apply jax.vmap over a per-instance solve rather than passing a batched flag"
        )
    return flag


@jax.custom_jvp
def guard_unconverged_tangents(  # noqa: DOC502  # raised by _validate_converged_flag
    value: jax.Array,
    is_converged: ArrayLike,
) -> jax.Array:
    """Return ``value`` unchanged while poisoning forward and reverse tangents if unconverged.

    Under ``jax.jit`` and ``jax.vmap``, batched iterative solves execute in lockstep on device: one
    instance can fail to converge while sibling lanes succeed, and primal callers routinely inspect
    ``(solution, status)`` without differentiating. Raising a host runtime error on a failed solve
    would abort the entire compiled batch and force a device-to-host synchronization barrier,
    whereas returning finite pseudo-gradients from an unconverged iterate silently corrupts
    optimization. Marking tangents and cotangents with ``NaN`` per unconverged instance preserves
    branch-free lockstep primal execution while guaranteeing that no failed derivative passes as
    finite.

    Note:
        * **Masking failed lanes of a shared parameter (double-``where`` recipe):** Because a
          ``@jax.custom_jvp`` rule must be linear in the tangent vector
          (``v_dot -> scale * v_dot``), its reverse-mode transpose multiplies incoming cotangents
          by ``scale``. Masking a failed batch lane only on the output
          (``jnp.where(ok, loss(x_star), 0.0)``) passes a ``0.0`` cotangent into
          ``0.0 * NaN = NaN`` for any upstream parameter ``theta`` shared across lanes. To
          accumulate gradients over the converged lanes only, detach refused lanes on the **input**
          before the guarded solve in addition to masking the output (JAX's double-``where``
          pattern):

          ``theta_lane = jnp.where(ok, theta, jax.lax.stop_gradient(theta))``
        * **Disconnected forward-mode inputs:** For upstream inputs with no dependency path through
          the guarded solve, :func:`jax.jacfwd` instantiates zero tangents and multiplies them by
          ``NaN`` (yielding ``NaN``), whereas :func:`jax.jacrev` propagates cotangents only along
          active dependency edges.

    Args:
        value: Solver output array ``x*`` for one solve instance.
        is_converged: Scalar (0-D) boolean flag (e.g. ``is_successful(status)``) indicating
            convergence of this solve instance.

    Returns:
        Primal ``value`` unchanged; ``NaN`` tangents and cotangents when ``~is_converged``.

    Raises:
        TypeError: If ``is_converged`` does not have boolean dtype.
        ValueError: If ``is_converged`` is not a 0-D scalar (batch via :func:`jax.vmap`).
    """
    _validate_converged_flag(is_converged)
    return value


def _scale_tangents_by_flag(flag: jax.Array, value_dot: jax.Array) -> jax.Array:
    """Multiply ``value_dot`` by ``1`` when ``flag`` holds and by ``NaN`` otherwise.

    Avoids materializing an eager ``NaN`` constant before masking (which would raise under
    ``jax.debug_nans(True)`` even when ``flag`` is ``True``) by casting ``flag`` to
    ``value_dot.dtype`` and evaluating ``value_dot * (denom / denom)``: ``1 / 1 = 1`` when
    ``flag`` is ``True`` and ``0 / 0 = NaN`` when ``flag`` is ``False``, preserving strict
    dtype promotion across real and complex floating dtypes.
    """
    denom = flag.astype(value_dot.dtype)
    return value_dot * (denom / denom)


def _guard_unconverged_tangents_jvp(
    primals: tuple[jax.Array, jax.Array],
    tangents: tuple[jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """Multiply tangent vectors by ``1`` when converged and ``NaN`` otherwise."""
    value, is_converged = primals
    flag = _validate_converged_flag(is_converged)
    value_dot, _ = tangents
    return guard_unconverged_tangents(value, flag), _scale_tangents_by_flag(flag, value_dot)


guard_unconverged_tangents.defjvp(_guard_unconverged_tangents_jvp)


@jax.custom_jvp
def guard_nonfinite_tangents(value: jax.Array) -> jax.Array:
    """Return ``value`` unchanged while poisoning derivatives if any primal entry is non-finite.

    Unlike :func:`guard_unconverged_tangents`, which consumes an external scalar boolean flag,
    this single-argument guard inspects ``jnp.all(jnp.isfinite(value))`` strictly inside its
    ``defjvp`` rule while keeping the primal body a pure linear identity (``return value``).
    Keeping the primal body linear avoids emitting non-transposable ``is_finite`` / ``reduce_and``
    primitives into linear traces, so linear tangent solvers passed to
    :func:`jax.lax.custom_root` transpose cleanly under deferred reverse-mode differentiation
    while still poisoning first- and higher-order derivatives whenever a primal solve is refused
    with ``NaN`` or ``Inf``.

    Args:
        value: Solver output array for one solve instance (batch across instances with
            :func:`jax.vmap` so each lane checks its own finiteness independently).

    Returns:
        Primal ``value`` unchanged; ``NaN`` tangents and cotangents when any entry of ``value``
        is non-finite.
    """
    return value


def _guard_nonfinite_tangents_jvp(
    primals: tuple[jax.Array],
    tangents: tuple[jax.Array],
) -> tuple[jax.Array, jax.Array]:
    """Multiply tangent vectors by ``1`` when ``value`` is finite and ``NaN`` otherwise."""
    (value,) = primals
    (value_dot,) = tangents
    return (
        guard_nonfinite_tangents(value),
        _scale_tangents_by_flag(jnp.all(jnp.isfinite(value)), value_dot),
    )


guard_nonfinite_tangents.defjvp(_guard_nonfinite_tangents_jvp)


def nan_when_false(condition: ArrayLike, value: ArrayLike) -> jax.Array:
    """Return ``value`` where ``condition`` holds and ``NaN`` elsewhere without eager ``NaN``.

    Evaluating ``jnp.where(condition, value, jnp.nan)`` materializes a ``NaN`` array before
    selecting and therefore fails under ``jax.debug_nans(True)`` even when every entry of
    ``condition`` is ``True``. Casting ``condition`` to ``value.dtype`` and selecting
    ``denom / denom`` on the ``False`` branch produces ``1 / 1 = 1`` when ``condition`` holds
    (zero ``NaN`` created) and ``0 / 0 = NaN`` only where ``condition`` is ``False``, while
    preserving exact primal values and zero derivatives at masked positions.

    Args:
        condition: Boolean array or scalar broadcastable against ``value``.
        value: Floating or complex array whose values are kept where ``condition`` is ``True``.

    Returns:
        Array matching the broadcast shape and dtype of ``value``, with ``NaN`` where
        ``condition`` is ``False``.

    Raises:
        TypeError: If ``condition`` does not have boolean dtype or ``value`` is not an inexact
            (floating or complex) array.
    """
    cond = (
        jnp.asarray(condition, dtype=jnp.bool_)
        if isinstance(condition, bool)
        else (condition if isinstance(condition, jax.Array) else jnp.asarray(condition))
    )
    if cond.dtype != jnp.bool_:
        raise TypeError(f"condition must have boolean dtype, got {cond.dtype}")
    val = value if isinstance(value, jax.Array) else jnp.asarray(value)
    if not jnp.issubdtype(val.dtype, jnp.inexact):
        raise TypeError(f"value must have an inexact (floating or complex) dtype, got {val.dtype}")
    denom = cond.astype(val.dtype)
    return jnp.where(cond, val, denom / denom)


def _check_matching_structure(solution: object, fallback: object) -> None:
    """Require ``solution`` and ``fallback`` to share identical pytree structures."""
    sol_struct = jax.tree.structure(solution)
    fb_struct = jax.tree.structure(fallback)
    if sol_struct != fb_struct:
        raise ValueError(
            "solution and fallback must have the same pytree structure, "
            f"got {sol_struct} vs {fb_struct}"
        )


def _mask_tangent_if_inexact(tangent: jax.Array, ok: jax.Array) -> jax.Array:
    """Zero inexact tangents on unconverged instances while leaving ``float0`` untouched."""
    if tangent.dtype == jax.dtypes.float0:
        return tangent
    return jnp.where(ok, tangent, jnp.zeros_like(tangent))


def _select_tangent_leaf(
    selected: jax.Array,
    sol_t: jax.Array,
    fb_t: jax.Array,
    ok: jax.Array,
) -> jax.Array:
    """Select converged solver tangents or fallback tangents matching ``selected``."""
    if not jnp.issubdtype(selected.dtype, jnp.inexact):
        return jnp.zeros(selected.shape, dtype=jax.dtypes.float0)
    sol_inexact = (
        jnp.zeros(selected.shape, dtype=selected.dtype)
        if sol_t.dtype == jax.dtypes.float0
        else jnp.broadcast_to(sol_t.astype(selected.dtype), selected.shape)
    )
    fb_inexact = (
        jnp.zeros(selected.shape, dtype=selected.dtype)
        if fb_t.dtype == jax.dtypes.float0
        else jnp.broadcast_to(fb_t.astype(selected.dtype), selected.shape)
    )
    return jnp.where(ok, sol_inexact, fb_inexact)


@functools.partial(jax.custom_jvp, nondiff_argnums=(0,))
def select_converged_or_fallback[Args, Out](  # noqa: DOC502  # raised by flag/structure validators
    solve_fn: Callable[[Args], tuple[Out, jax.Array]],
    args: Args,
    fallback: Out,
) -> tuple[Out, jax.Array]:
    """Run ``solve_fn(args)`` and fall back to ``fallback`` on non-convergence with exact AD.

    When a solver poisons its derivatives on unconverged instances (for example via
    :func:`guard_unconverged_tangents` or :func:`guard_nonfinite_tangents`), masking its output
    with a plain ``jnp.where(is_converged, solution, fallback)`` leaks ``0 * NaN = NaN`` into
    shared-parameter reverse-mode cotangents. This wrapper linearizes ``solve_fn`` and masks
    input tangents by ``is_converged`` before the linearized solve so reverse-mode transposition
    yields exact ``0`` cotangents through the unconverged solver branch and exact fallback
    gradients through ``fallback``, in a single evaluation of ``solve_fn``.

    First-order forward/reverse differentiation (``jvp``, ``grad``, ``jacfwd``, ``jacrev``) and
    forward-over-reverse Hessians (``jax.hessian``) remain exact on both converged and fallback
    branches under ``jax.jit`` and ``jax.vmap``.

    Args:
        solve_fn: Callable taking ``args`` and returning ``(solution, is_converged)`` where
            ``is_converged`` is a 0-D boolean array.
        args: Pytree of inputs forwarded to ``solve_fn`` (may contain non-inexact leaves).
        fallback: Fallback output pytree matching the structure of ``solution``.

    Returns:
        Tuple ``(selected, is_converged)`` selecting ``solution`` when ``is_converged`` holds
        and ``fallback`` otherwise.

    Raises:
        TypeError: If ``is_converged`` returned by ``solve_fn`` is not boolean.
        ValueError: If ``is_converged`` is not a 0-D scalar, or ``solution`` and ``fallback``
            differ in pytree structure.
    """
    solution, is_converged = solve_fn(args)
    ok = _validate_converged_flag(is_converged)
    _check_matching_structure(solution, fallback)
    selected = jax.tree.map(lambda s, fb: jnp.where(ok, s, fb), solution, fallback)
    return selected, ok


def _select_converged_or_fallback_jvp[Args, Out](
    solve_fn: Callable[[Args], tuple[Out, jax.Array]],
    primals: tuple[Args, Out],
    tangents: tuple[Args, Out],
) -> tuple[tuple[Out, jax.Array], tuple[Out, jax.Array]]:
    """Propagate solver tangents when converged and fallback tangents without ``0 * NaN``."""
    args, fallback = primals
    t_args, t_fallback = tangents
    (solution, is_converged), linear_solve = jax.linearize(solve_fn, args)
    ok = _validate_converged_flag(is_converged)
    _check_matching_structure(solution, fallback)
    masked_t_args = jax.tree.map(lambda t: _mask_tangent_if_inexact(t, ok), t_args)
    sol_t, _ = linear_solve(masked_t_args)
    selected = jax.tree.map(lambda s, fb: jnp.where(ok, s, fb), solution, fallback)
    selected_t = jax.tree.map(
        lambda sel, st, ft: _select_tangent_leaf(sel, st, ft, ok),
        selected,
        sol_t,
        t_fallback,
    )
    ok_t = jnp.zeros(ok.shape, dtype=jax.dtypes.float0)
    return (selected, ok), (selected_t, ok_t)


select_converged_or_fallback.defjvp(_select_converged_or_fallback_jvp)


__all__ = [
    "guard_nonfinite_tangents",
    "guard_unconverged_tangents",
    "nan_when_false",
    "select_converged_or_fallback",
]
