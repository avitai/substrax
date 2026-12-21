"""Traced solver outcomes and implicit-differentiation tangent guards.

Provides append-only integer status codes (:class:`Status`), traced success and composition
predicates (:func:`is_successful`, :func:`combine_statuses`), host-side status descriptions
(:func:`message`), :func:`guard_unconverged_tangents` for explicit status-flag derivative
poisoning, and :func:`guard_nonfinite_tangents` for linearity-preserving finiteness derivative
poisoning inside :func:`jax.lax.custom_root` tangent solvers.
"""

from substrax.solver.implicit import (
    guard_nonfinite_tangents,
    guard_unconverged_tangents,
    nan_when_false,
    select_converged_or_fallback,
)
from substrax.solver.status import combine_statuses, is_successful, message, Status


__all__ = [
    "Status",
    "combine_statuses",
    "guard_nonfinite_tangents",
    "guard_unconverged_tangents",
    "is_successful",
    "message",
    "nan_when_false",
    "select_converged_or_fallback",
]
