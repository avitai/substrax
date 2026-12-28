"""The matrix of a linear map, computed a chunk of columns at a time."""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax.typing import DTypeLike

from substrax.control_flow import check_batch_size, map_in_chunks
from substrax.validation import validate_positive_int


def materialize_linear_map(  # noqa: DOC503  # TypeError raised via validate_positive_int/check_batch_size
    linear_fn: Callable[[jax.Array], jax.Array],
    size: int,
    dtype: DTypeLike,
    *,
    batch_size: int | None = None,
) -> jax.Array:
    """The matrix whose column ``j`` is ``linear_fn`` applied to the ``j``-th basis vector.

    ``lineax`` materialises an operator by mapping it over ``eye(size)`` in one ``jax.vmap``
    (``lineax/_operator.py:1329-1346`` at ``v0.1.0``), which is ``batch_size=None`` here. When
    ``linear_fn`` is a linearized residual, every intermediate of that one call is ``size``
    times the intermediate of a single application; ``batch_size`` caps the factor at
    ``batch_size``. The basis vectors are built per chunk, so the identity matrix is never
    formed. Because ``materialize_linear_map`` cannot inspect arrays closed over by
    ``linear_fn``, any narrow floating-point array (``bfloat16`` or ``float16``) closed over by
    ``linear_fn`` still accumulates reverse-mode scan cotangents in its own dtype when
    ``batch_size`` is set.

    Args:
        linear_fn: Linear map from a vector of length ``size`` to a one-dimensional vector.
        size: Length of the map's input vector, the number of columns.
        dtype: Dtype of the basis vectors.
        batch_size: ``None`` maps every column at once; an int maps that many columns at a time,
            each chunk rematerialized under differentiation.

    Returns:
        Array of shape ``(output length, size)``.

    Raises:
        TypeError: If ``size`` or non-``None`` ``batch_size`` is a ``bool``, non-integer, or
            tracer.
        ValueError: If ``size`` or ``batch_size`` is less than ``1``, or the map's output is
            not one-dimensional.
    """
    size = validate_positive_int(size, "size")
    checked_batch_size = check_batch_size(batch_size)
    out = jax.eval_shape(linear_fn, jax.ShapeDtypeStruct((size,), dtype))
    if len(out.shape) != 1:
        msg = f"linear_fn must return a one-dimensional vector, got shape {out.shape}"
        raise ValueError(msg)

    def column(index: jax.Array) -> jax.Array:
        return linear_fn(jax.nn.one_hot(index, size, dtype=dtype))

    return map_in_chunks(column, jnp.arange(size), checked_batch_size).T
