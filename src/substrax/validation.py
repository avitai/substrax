"""Host-side PEP 357 integer validators shared across the Avitai packages.

Importing this module loads only the Python standard library (no ``jax`` or ``numpy``).
Both validators follow PEP 357 (``operator.index``), matching JAX's own static integer
argument protocol (``jax/_src/util.py:457,591`` and ``jax/_src/lax/lax.py:3407``), with
an explicit ``bool`` refusal so ``True`` and ``False`` are never accepted as integers.
"""

from __future__ import annotations

import operator


def _coerce_index(value: object, name: str) -> int:
    """Coerce an integer-like object via ``operator.index``, refusing ``bool``."""
    if isinstance(value, bool):
        msg = f"{name} must be an integer, not bool (got {value!r})"
        raise TypeError(msg)
    try:
        return operator.index(value)  # type: ignore[arg-type]
    except TypeError as exc:
        msg = (
            f"{name} must be an integer (PEP 357 __index__), got {type(value).__name__}: {value!r}"
        )
        raise TypeError(msg) from exc


def validate_positive_int(  # noqa: DOC503  # TypeError raised via _coerce_index
    value: object, name: str = "value"
) -> int:
    """Validate that ``value`` is a positive integer ``>= 1`` and return a Python ``int``.

    Accepts Python ``int``, NumPy integer scalars (e.g. ``np.int64(3)``), and concrete
    0-D JAX integer arrays via ``operator.index``. Rejects ``bool``, ``np.bool_``,
    floating-point values, non-scalar arrays, and JAX tracers with ``TypeError``, and
    rejects integers ``< 1`` with ``ValueError``.

    Args:
        value: Candidate integer-like value.
        name: Parameter or field name included in error messages.

    Returns:
        Validated plain Python ``int`` strictly greater than zero.

    Raises:
        TypeError: If ``value`` is a ``bool``, non-integer, non-scalar array, or tracer.
        ValueError: If the integer value is less than ``1``.
    """
    result = _coerce_index(value, name)
    if result < 1:
        msg = f"{name} must be a positive integer >= 1, got {result}"
        raise ValueError(msg)
    return result


def validate_non_negative_int(  # noqa: DOC503  # TypeError raised via _coerce_index
    value: object, name: str = "value"
) -> int:
    """Validate that ``value`` is a non-negative integer ``>= 0`` and return a Python ``int``.

    Accepts Python ``int``, NumPy integer scalars (e.g. ``np.int64(0)``), and concrete
    0-D JAX integer arrays via ``operator.index``. Rejects ``bool``, ``np.bool_``,
    floating-point values, non-scalar arrays, and JAX tracers with ``TypeError``, and
    rejects integers ``< 0`` with ``ValueError``.

    Args:
        value: Candidate integer-like value.
        name: Parameter or field name included in error messages.

    Returns:
        Validated plain Python ``int`` greater than or equal to zero.

    Raises:
        TypeError: If ``value`` is a ``bool``, non-integer, non-scalar array, or tracer.
        ValueError: If the integer value is negative.
    """
    result = _coerce_index(value, name)
    if result < 0:
        msg = f"{name} must be a non-negative integer >= 0, got {result}"
        raise ValueError(msg)
    return result


__all__ = [
    "validate_non_negative_int",
    "validate_positive_int",
]
