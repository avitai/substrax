"""Zero-allocation ``jax.ShapeDtypeStruct`` template helpers for Orbax checkpoint restore."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike, DTypeLike


type StructSpecTree = jax.ShapeDtypeStruct | dict[str, StructSpecTree] | list[StructSpecTree]


def _extract_array_meta(arr: ArrayLike | jax.ShapeDtypeStruct) -> tuple[tuple[int, ...], Any, Any]:
    """Read ``(shape, dtype, sharding)`` without device allocation or x64 truncation."""
    if hasattr(arr, "shape") and hasattr(arr, "dtype"):
        shape = tuple(int(dim) for dim in arr.shape)  # type: ignore[union-attr]
        return shape, arr.dtype, getattr(arr, "sharding", None)  # type: ignore[union-attr]
    host_arr = np.asarray(arr)
    return tuple(int(dim) for dim in host_arr.shape), host_arr.dtype, None


def _parse_spec_shape(raw_shape: list[Any]) -> tuple[int, ...]:
    """Validate and convert a JSON shape list to a tuple of non-negative ints."""
    dims: list[int] = []
    for dim in raw_shape:
        if not isinstance(dim, int) or isinstance(dim, bool) or dim < 0:
            raise ValueError(f"Spec shape entries must be non-negative ints, got {raw_shape!r}")
        dims.append(dim)
    return tuple(dims)


def _parse_spec_dtype(raw_dtype: object, fallback_dtype: DTypeLike) -> np.dtype[Any]:
    """Resolve a JSON dtype string, falling back cleanly when missing or unrecognized."""
    if isinstance(raw_dtype, str):
        try:
            return np.dtype(raw_dtype)
        except (TypeError, ValueError):
            return np.dtype(fallback_dtype)
    return np.dtype(fallback_dtype)


def _is_leaf_spec(node: Mapping[Any, Any]) -> bool:
    """Return ``True`` when ``node`` is a leaf ``{"shape": [...], "dtype": "..."}`` spec."""
    return (
        set(node.keys()) == {"shape", "dtype"}
        and isinstance(node["shape"], list)
        and isinstance(node["dtype"], str)
    )


def array_spec_json(arr: ArrayLike | jax.ShapeDtypeStruct) -> dict[str, Any]:
    """Serialize an array's ``(shape, dtype)`` metadata as a JSON-safe dictionary.

    Reads ``shape`` and ``dtype`` directly on array-like objects and
    ``jax.ShapeDtypeStruct`` without allocating device buffers or truncating 64-bit dtypes.

    Args:
        arr: Array, NumPy array, ``jax.ShapeDtypeStruct``, or scalar leaf.

    Returns:
        Dictionary ``{"shape": [...], "dtype": "<dtype>"}``.
    """
    shape, dtype, _ = _extract_array_meta(arr)
    return {"shape": list(shape), "dtype": str(dtype)}


def to_shape_dtype_struct(arr: ArrayLike | jax.ShapeDtypeStruct) -> jax.ShapeDtypeStruct:
    """Build a zero-allocation ``jax.ShapeDtypeStruct`` preserving ``arr`` sharding when present.

    Args:
        arr: Array, NumPy array, ``jax.ShapeDtypeStruct``, or scalar leaf to describe.

    Returns:
        ``jax.ShapeDtypeStruct`` with matching shape, dtype, and sharding.
    """
    shape, dtype, sharding = _extract_array_meta(arr)
    return jax.ShapeDtypeStruct(shape, dtype, sharding=sharding)


def struct_from_spec(  # noqa: DOC502  # ValueError raised via _parse_spec_shape
    spec_obj: object,
    fallback_dtype: DTypeLike = jnp.float32,
) -> jax.ShapeDtypeStruct:
    """Synthesize a zero-allocation ``jax.ShapeDtypeStruct`` from a JSON ``(shape, dtype)`` spec.

    Args:
        spec_obj: JSON-decoded mapping with ``"shape"`` (list of non-negative ints) and
            ``"dtype"`` (str).
        fallback_dtype: Dtype used when ``spec_obj`` omits or cannot provide a valid dtype.

    Returns:
        ``jax.ShapeDtypeStruct`` reconstructed from ``spec_obj``.

    Raises:
        ValueError: If ``"shape"`` is a list containing non-integer, boolean, or negative entries.
    """
    if isinstance(spec_obj, Mapping):
        raw_shape = spec_obj.get("shape", [])
        raw_dtype = spec_obj.get("dtype")
        if isinstance(raw_shape, list):
            shape = _parse_spec_shape(raw_shape)
            dt = _parse_spec_dtype(raw_dtype, fallback_dtype)
            return jax.ShapeDtypeStruct(shape, dt)
    return jax.ShapeDtypeStruct((), np.dtype(fallback_dtype))


def struct_tree_from_specs(
    node: object,
    fallback_dtype: DTypeLike = jnp.float32,
) -> StructSpecTree:
    """Recursively reconstruct a PyTree of ``jax.ShapeDtypeStruct`` leaves from JSON specs.

    Args:
        node: JSON-decoded mapping/list tree whose leaves are ``{"shape": [...], "dtype": "..."}``
            mappings produced by :func:`array_spec_json`.
        fallback_dtype: Dtype used when a leaf spec omits a valid dtype string.

    Returns:
        Nested ``dict``/``list`` tree of ``jax.ShapeDtypeStruct`` leaves suitable for
        :meth:`~substrax.checkpoint.OrbaxCheckpointStore.restore`.
    """
    if isinstance(node, Mapping):
        if _is_leaf_spec(node):
            return struct_from_spec(node, fallback_dtype)
        return {str(key): struct_tree_from_specs(val, fallback_dtype) for key, val in node.items()}
    if isinstance(node, list):
        return [struct_tree_from_specs(item, fallback_dtype) for item in node]
    return struct_from_spec(node, fallback_dtype)


__all__ = [
    "StructSpecTree",
    "array_spec_json",
    "struct_from_spec",
    "struct_tree_from_specs",
    "to_shape_dtype_struct",
]
