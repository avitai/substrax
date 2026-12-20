"""Tangent guards for implicitly differentiated iterative, root, and linear solves."""

from __future__ import annotations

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
    """Multiply ``value_dot`` by ``1`` when ``flag`` holds and by ``NaN`` otherwise."""
    scale = jnp.where(
        flag,
        jnp.ones((), dtype=value_dot.dtype),
        jnp.asarray(jnp.nan, dtype=value_dot.dtype),
    )
    return scale * value_dot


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


__all__ = ["guard_nonfinite_tangents", "guard_unconverged_tangents"]
