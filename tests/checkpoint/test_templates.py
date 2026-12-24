"""Tests for zero-allocation Orbax checkpoint ShapeDtypeStruct template helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from substrax.checkpoint import (
    array_spec_json,
    OrbaxCheckpointStore,
    struct_from_spec,
    struct_tree_from_specs,
    to_shape_dtype_struct,
)


def test_checkpoint_templates_preserve_float64_and_round_trip_with_orbax(tmp_path: Path) -> None:
    """array_spec_json / to_shape_dtype_struct preserve 64-bit NumPy dtypes and ShapeDtypeStruct."""
    arr64 = np.arange(6, dtype=np.float64).reshape(2, 3)
    spec64 = array_spec_json(arr64)
    assert spec64 == {"shape": [2, 3], "dtype": "float64"}

    sds64 = to_shape_dtype_struct(arr64)
    assert sds64.shape == (2, 3)
    assert sds64.dtype == np.dtype(np.float64)
    assert to_shape_dtype_struct(sds64) == sds64
    assert array_spec_json(sds64) == spec64

    # Empty-shape and scalar round-trips.
    empty_arr = np.zeros((0, 3), dtype=np.int32)
    assert struct_from_spec(array_spec_json(empty_arr)) == jax.ShapeDtypeStruct(
        (0, 3), np.dtype(np.int32)
    )
    scalar_spec = array_spec_json(np.float32(1.0))
    assert struct_from_spec(scalar_spec) == jax.ShapeDtypeStruct((), np.dtype(np.float32))

    # OrbaxCheckpointStore end-to-end restore with float64 + float32 JAX leaves.
    with jax.enable_x64(True):
        jax64 = jnp.asarray(arr64, dtype=jnp.float64)
        tree: dict[str, Any] = {
            "weights64": jax64,
            "bias": jnp.zeros((3,), dtype=jnp.float32),
            "history": [jnp.ones((2,), dtype=jnp.int32)],
        }
        specs = jax.tree.map(array_spec_json, tree)
        reconstructed = struct_tree_from_specs(specs)
        store = OrbaxCheckpointStore(tmp_path / "ckpt")
        store.save(1, {"model": tree}, extra={"specs": specs})
        restored = store.restore(1, templates={"model": reconstructed})
        restored_model: dict[str, Any] = restored.items["model"]
        np.testing.assert_array_equal(np.asarray(restored_model["weights64"]), arr64)
        assert np.asarray(restored_model["weights64"]).dtype == np.dtype(np.float64)
        np.testing.assert_array_equal(np.asarray(restored_model["bias"]), np.asarray(tree["bias"]))


def test_struct_spec_collision_fallback_and_validation() -> None:
    """User dicts named 'shape'/'dtype' are not misclassified; bad shapes raise ValueError."""
    collision_tree = {
        "shape": {"shape": [2], "dtype": "float32"},
        "dtype": {"shape": [3], "dtype": "int32"},
    }
    parsed = struct_tree_from_specs(collision_tree)
    assert isinstance(parsed, dict)
    assert parsed["shape"] == jax.ShapeDtypeStruct((2,), np.dtype(np.float32))
    assert parsed["dtype"] == jax.ShapeDtypeStruct((3,), np.dtype(np.int32))

    # Unrecognized or missing dtype falls back cleanly to fallback_dtype.
    fb = struct_from_spec({"shape": [4], "dtype": "not_a_dtype"}, fallback_dtype=jnp.float64)
    assert fb == jax.ShapeDtypeStruct((4,), np.dtype(np.float64))
    assert struct_from_spec("invalid", fallback_dtype=jnp.int32) == jax.ShapeDtypeStruct(
        (), np.dtype(np.int32)
    )

    # Corrupt, bool, float, or negative shape dimensions fail fast.
    for bad_type_shape in [["bad"], [True, 3], [1.5, 3]]:
        with pytest.raises(TypeError, match="shape entry"):
            struct_from_spec({"shape": bad_type_shape, "dtype": "float32"})
    with pytest.raises(ValueError, match="shape entry"):
        struct_from_spec({"shape": [-1, 3], "dtype": "float32"})
    parsed_np = struct_from_spec({"shape": [np.int64(2), np.int64(3)], "dtype": "float32"})
    assert parsed_np == jax.ShapeDtypeStruct((2, 3), np.dtype(np.float32))
    assert all(type(dim) is int for dim in parsed_np.shape)
