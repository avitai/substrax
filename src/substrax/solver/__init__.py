"""Traced solver outcomes and implicit-differentiation tangent guards.

Provides append-only integer status codes (:class:`Status`), traced success and composition
predicates (:func:`is_successful`, :func:`combine_statuses`), host-side status descriptions
(:func:`message`), and :func:`guard_unconverged_tangents` for poisoning first- and higher-order
derivatives through unconverged solves without breaking ``jax.jit`` or ``jax.vmap``.
"""

from substrax.solver.implicit import guard_unconverged_tangents
from substrax.solver.status import combine_statuses, is_successful, message, Status


__all__ = [
    "Status",
    "combine_statuses",
    "guard_unconverged_tangents",
    "is_successful",
    "message",
]
