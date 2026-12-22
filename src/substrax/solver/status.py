"""The outcome of a solve, as a value that survives a JAX transform.

A solver's outcome is ordinary data, not an exception: under ``vmap`` some elements of a batch
succeed while others do not, and a Python ``bool`` cannot represent that. It cannot even be
produced: ``bool()`` on a traced comparison raises ``ConcretizationTypeError``, so a result holding
one cannot be built inside ``jit``. A Python scalar on a frozen dataclass also rides in the
pytree's static metadata, which is part of the ``jit`` cache key, so each distinct outcome compiles
its own program.

So the status that travels is an ``int32`` array. The names are host-side constants; only the
integer crosses a transform. This is what JAX does itself (``jax.scipy.optimize.OptimizeResults``
declares ``status: int | Array``) and what LAPACK does, where the ``info`` code is shaped like the
batch dimensions.

**Success is several codes, not one.** A solve stopped early by request, or stalled at a point that
is genuinely a solution at working-precision rounding limits, has succeeded; a solve stalled short
of one has not. The same mechanism (steps reaching zero) is a failure in the first case and a
success in the second, so the question is semantic and cannot be answered by a single equality
flag. Ask :func:`is_successful`; never ``status == Status.SUCCESS``.

Codes are append-only. They are compared and persisted across packages, so renumbering one silently
changes the meaning of stored results.

References:
    * Paige, C. C., & Saunders, M. A. (1982). "LSQR: An algorithm for sparse linear equations and
      sparse least squares." *ACM Trans. Math. Softw.* 8(1), 43-71 (§6, distinct status codes for
      tolerance convergence versus machine-precision limit).
    * Rackauckas, C., & Nie, Q. (2017). "DifferentialEquations.jl - A performant and feature-rich
      ecosystem for solving differential equations in Julia." *J. Open Res. Softw.* 5(1), 15
      (multi-code solver return taxonomy queried through a success predicate).
"""

from __future__ import annotations

import enum
from typing import Final

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike


class Status(enum.IntEnum):
    """Why a solve stopped.

    Host-side constants. The value that crosses a transform is the plain integer, so a status may
    be compared, selected with ``jnp.where``, and batched like any array.
    """

    DEFAULT = 0
    """No outcome was reported. Not a success, so an unset result cannot pass for a good one."""

    SUCCESS = 1
    """Converged to the requested tolerance."""

    TERMINATED = 2
    """Stopped early because the caller asked it to. A success: the solve did as told."""

    STALLED_SUCCESS = 3
    """Steps went to zero at a point that satisfies the problem at working precision."""

    MAX_ITERS = 4
    """The iteration budget ran out before the tolerance was met."""

    STALLED = 5
    """Steps went to zero short of a solution."""

    NONFINITE = 6
    """A NaN or an infinity appeared."""

    CONVERGENCE_FAILURE = 7
    """The iteration ran but did not approach a solution."""

    LINEAR_SOLVE_FAILED = 8
    """An inner linear solve did not succeed, so the outer step could not be taken."""

    STEP_TOO_SMALL = 9
    """The step size fell below what the scheme can represent."""

    INITIAL_FAILURE = 10
    """The initial inputs or bounds did not satisfy the problem preconditions."""

    PRIMAL_INFEASIBLE = 11
    """No primal point satisfies the problem constraints."""

    DUAL_INFEASIBLE = 12
    """The dual problem is infeasible (the primal objective is unbounded)."""


_SUCCESSFUL: Final[tuple[int, ...]] = (
    Status.SUCCESS,
    Status.TERMINATED,
    Status.STALLED_SUCCESS,
)

_MESSAGES: Final[dict[int, str]] = {
    Status.DEFAULT: "The solve reported no outcome.",
    Status.SUCCESS: "",
    Status.TERMINATED: "The solve stopped early at the caller's request.",
    Status.STALLED_SUCCESS: "Steps reached zero at a point that satisfies the problem.",
    Status.MAX_ITERS: "The iteration budget ran out before the tolerance was met.",
    Status.STALLED: "Steps reached zero before a solution was found.",
    Status.NONFINITE: "A non-finite value appeared during the solve.",
    Status.CONVERGENCE_FAILURE: "The iteration did not approach a solution.",
    Status.LINEAR_SOLVE_FAILED: "An inner linear solve failed, so the step could not be taken.",
    Status.STEP_TOO_SMALL: "The step size fell below what the scheme can represent.",
    Status.INITIAL_FAILURE: (
        "The initial inputs or bounds did not satisfy the problem preconditions."
    ),
    Status.PRIMAL_INFEASIBLE: "No primal point satisfies the problem constraints.",
    Status.DUAL_INFEASIBLE: "The dual problem is infeasible (the primal objective is unbounded).",
}


_INT32_MIN: Final[int] = -(1 << 31)
_INT32_MAX: Final[int] = (1 << 31) - 1
_OUT_OF_RANGE_INT32_SENTINEL: Final[int] = -1


def _coerce_host_status_int32(status: ArrayLike, *, name: str) -> jax.Array:
    """Coerce host integer ``status`` to ``int32`` without ``2**32`` wrap when ``x64`` is off."""
    host = np.asarray(status)
    if host.dtype == np.bool_:
        raise TypeError(f"{name} must have an integer dtype, got {host.dtype}")
    if host.dtype == object:
        flat = host.reshape(-1).tolist()
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in flat):
            raise TypeError(f"{name} must have an integer dtype, got {host.dtype}")
        clamped = [
            v if _INT32_MIN <= v <= _INT32_MAX else _OUT_OF_RANGE_INT32_SENTINEL for v in flat
        ]
        return jnp.asarray(np.asarray(clamped, dtype=np.int32).reshape(host.shape))
    if not np.issubdtype(host.dtype, np.integer):
        raise TypeError(f"{name} must have an integer dtype, got {host.dtype}")
    if np.issubdtype(host.dtype, np.unsignedinteger):
        in_range = host <= _INT32_MAX
        clipped = np.minimum(host, np.array(_INT32_MAX, dtype=host.dtype)).astype(np.int32)
    else:
        in_range = (host >= _INT32_MIN) & (host <= _INT32_MAX)
        clipped = np.clip(host, _INT32_MIN, _INT32_MAX).astype(np.int32)
    return jnp.asarray(np.where(in_range, clipped, np.int32(_OUT_OF_RANGE_INT32_SENTINEL)))


def _require_integer_status(status: ArrayLike, *, name: str = "status") -> jax.Array:
    """Validate that ``status`` is a JAX integer array (refusing booleans and non-integers)."""
    if isinstance(status, bool):
        raise TypeError(f"{name} must be an integer status code, got bool")
    if isinstance(status, jax.Array):
        arr = status
    elif not jax.config.jax_enable_x64:
        arr = _coerce_host_status_int32(status, name=name)
    else:
        arr = jnp.asarray(status)
    if not jnp.issubdtype(arr.dtype, jnp.integer):
        raise TypeError(f"{name} must have an integer dtype, got {arr.dtype}")
    return arr


def is_successful(  # noqa: DOC502  # TypeError raised by _require_integer_status
    status: ArrayLike,
) -> jax.Array:
    """Whether a status is one of the successful outcomes.

    Traced throughout: the result is a boolean **array**, so under ``vmap`` it carries one answer
    per batch element. It is therefore not usable in a Python ``if`` inside traced code, which is
    the point: branching on an outcome forces a host sync.

    The successful codes are built inside the call in ``status``'s own integer width rather than
    narrowing to ``int32`` or allocating at module scope (and when ``x64`` is disabled, host 64-bit
    or arbitrary-precision Python integers outside ``int32`` range are clamped to an unsuccessful
    sentinel before device conversion), so importing this module does not initialise a JAX backend
    and 64-bit host or ``x64`` device integers never wrap around modulo ``2**32``.

    Args:
        status: An integer status, scalar or batched.

    Returns:
        A boolean array of the same shape as ``status``.

    Raises:
        TypeError: If ``status`` is a boolean or non-integer value.
    """
    arr = _require_integer_status(status, name="status")
    return jnp.isin(arr, jnp.asarray(_SUCCESSFUL, dtype=arr.dtype))


def _message_for_code(code: int) -> str:
    """Lookup one integer status code in ``_MESSAGES`` or raise ``ValueError``."""
    try:
        return _MESSAGES[code]
    except KeyError as error:
        raise ValueError(f"unknown solver status code: {code}") from error


def _message_from_object_array(codes: np.ndarray) -> str | list[str]:
    """Validate an ``object``-dtype integer status array and render its messages."""
    flat = codes.reshape(-1).tolist()
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in flat):
        raise TypeError(f"status must have an integer dtype, got {codes.dtype}")
    return _message_for_code(flat[0]) if codes.ndim == 0 else [_message_for_code(v) for v in flat]


def message(  # noqa: DOC502,DOC503  # TypeError/ValueError raised by helpers
    status: ArrayLike,
) -> str | list[str]:
    """The human-readable reason for a status, on the host.

    Text is not part of the traced result: it cannot be produced inside a transform, and a result
    object carrying strings would not be a pytree of arrays. Call this at the boundary, once, on a
    concrete status.

    Args:
        status: A concrete integer status, scalar or batched.

    Returns:
        One message for a scalar status, or one per element for a batched one.

    Raises:
        TypeError: If ``status`` is a boolean or non-integer value.
        ValueError: If ``status`` contains an unrecognized integer status code.
    """
    if isinstance(status, bool):
        raise TypeError("status must be an integer status code, got bool")
    if isinstance(status, int):
        return _message_for_code(status)
    codes = np.asarray(status)
    if codes.dtype == object:
        return _message_from_object_array(codes)
    if not np.issubdtype(codes.dtype, np.integer):
        raise TypeError(f"status must have an integer dtype, got {codes.dtype}")
    if codes.ndim == 0:
        return _message_for_code(int(codes))
    return [_message_for_code(int(code)) for code in codes.reshape(-1)]


def combine_statuses(  # noqa: DOC502  # TypeError raised by _require_integer_status
    first: ArrayLike,
    second: ArrayLike,
) -> jax.Array:
    """The outcome of two solves taken together: the first unsuccessful one.

    A combined solve succeeds only if both parts did, and when one fails its code is what a caller
    needs, so a failing code is kept in preference to a successful one and the earlier failure
    wins. Selection is by ``jnp.where`` rather than a branch, so the result stays traced and
    batches under ``vmap``.

    Args:
        first: Integer status of the solve whose failure takes precedence.
        second: Integer status of the other solve.

    Returns:
        The combined integer status array.

    Raises:
        TypeError: If ``first`` or ``second`` is a boolean or non-integer value.
    """
    first_arr = _require_integer_status(first, name="first")
    second_arr = _require_integer_status(second, name="second")
    with jax.numpy_dtype_promotion("standard"):
        out_dtype = jnp.result_type(first_arr, second_arr)
    return jnp.where(
        is_successful(first_arr),
        second_arr.astype(out_dtype),
        first_arr.astype(out_dtype),
    )


__all__ = ["Status", "combine_statuses", "is_successful", "message"]
