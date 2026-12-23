"""Tests for pinned-host offload policy and memory-kind placement helpers."""

from __future__ import annotations

from typing import Any

import jax
import jax.ad_checkpoint
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import AxisType, NamedSharding, PartitionSpec

from substrax.devices import (
    build_remat_offload_policy,
    offload_to_memory_kind,
    supports_pinned_host,
)
from substrax.testing.accuracy import assert_forward_error


class _DeviceWithoutPinnedHost:
    """Stub device exposing only on-device memory for fallback-branch testing."""

    id = 0
    platform = "cpu"
    device_kind = "cpu"

    class _Mem:
        kind = "device"

    def addressable_memories(self) -> tuple[_Mem, ...]:
        return (self._Mem(),)


def test_supports_pinned_host_and_remat_offload_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Offload policy handles both supported pinned_host and device-only fallback modes."""
    assert isinstance(supports_pinned_host(), bool)
    assert not supports_pinned_host(_DeviceWithoutPinnedHost())

    policy_state = build_remat_offload_policy(mode="state", checkpoint_names=("carry",))
    policy_dots = build_remat_offload_policy(mode="dots")
    assert callable(policy_state)
    assert callable(policy_dots)

    # Execute policy_dots inside jax.checkpoint and match uncheckpointed gradient.
    def matmul_fn(x: jax.Array, w: jax.Array) -> jax.Array:
        return jnp.sum(jnp.tanh(x @ w))

    x_in = jnp.ones((4, 3), dtype=jnp.float32)
    w_in = jnp.ones((3, 2), dtype=jnp.float32)
    g_dot_ref = jax.grad(matmul_fn)(x_in, w_in)
    g_dot = jax.grad(jax.checkpoint(matmul_fn, policy=policy_dots))(x_in, w_in)
    assert_forward_error(g_dot, g_dot_ref, condition=4.0, what="policy_dots checkpoint grad")

    # Fallback branches when pinned_host is unavailable on the host device.
    monkeypatch.setattr("substrax.devices.placement.supports_pinned_host", lambda: False)
    fb_dots = build_remat_offload_policy(mode="dots")
    assert fb_dots is jax.checkpoint_policies.dots_with_no_batch_dims_saveable
    fb_state = build_remat_offload_policy(
        mode="state", checkpoint_names=("carry",), save_names=("aux",)
    )

    def tagged_fn(x: jax.Array) -> jax.Array:
        y = jax.ad_checkpoint.checkpoint_name(x * jnp.asarray(2.0, dtype=x.dtype), "carry")
        z = jax.ad_checkpoint.checkpoint_name(y + jnp.asarray(1.0, dtype=x.dtype), "aux")
        return jnp.sum(z**2)

    g_fb_ref = jax.grad(tagged_fn)(x_in)
    g_fb = jax.grad(jax.checkpoint(tagged_fn, policy=fb_state))(x_in)
    assert_forward_error(g_fb, g_fb_ref, condition=2.0, what="fallback state checkpoint grad")

    with pytest.raises(ValueError, match="mode"):
        build_remat_offload_policy(mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="empty"):
        build_remat_offload_policy(mode="state", checkpoint_names=(), save_names=())
    with pytest.raises(ValueError, match="disjoint"):
        build_remat_offload_policy(mode="state", checkpoint_names=("a",), save_names=("a",))


def test_offload_to_memory_kind_preserves_named_and_unsharded_leaves() -> None:
    """offload_to_memory_kind moves jax.Array leaves and preserves NamedSharding."""
    devices = jax.devices()
    mesh = jax.make_mesh((len(devices),), ("data",), axis_types=(AxisType.Auto,))
    sharded = jax.device_put(
        jnp.arange(len(devices) * 2, dtype=jnp.float32),
        NamedSharding(mesh, PartitionSpec("data")),
    )
    tree: dict[str, Any] = {
        "sharded": sharded,
        "unsharded": jnp.ones((2, 3), dtype=jnp.float32),
        "meta": "keep",
    }
    moved = offload_to_memory_kind(tree, mesh, memory_kind="device")
    assert moved["meta"] == "keep"
    assert isinstance(moved["sharded"].sharding, NamedSharding)
    assert moved["sharded"].sharding.spec == PartitionSpec("data")
    assert moved["sharded"].sharding.memory_kind == "device"
    assert isinstance(moved["unsharded"].sharding, NamedSharding)
    assert moved["unsharded"].sharding.memory_kind == "device"
    np.testing.assert_array_equal(np.asarray(moved["sharded"]), np.asarray(sharded))

    if supports_pinned_host(devices[0]):
        pinned = offload_to_memory_kind(tree, mesh, memory_kind="pinned_host")
        assert isinstance(pinned["sharded"].sharding, NamedSharding)
        assert pinned["sharded"].sharding.spec == PartitionSpec("data")
        assert pinned["sharded"].sharding.memory_kind == "pinned_host"


@pytest.mark.parametrize("kind", ["", "nonexistent_kind"])
@pytest.mark.parametrize("tree_kind", ["arrays", "no_arrays"])
def test_offload_to_memory_kind_refuses_through_named_sharding(kind: str, tree_kind: str) -> None:
    """Invalid memory kinds are rejected directly by JAX's NamedSharding constructor."""
    devices = jax.devices()
    mesh = jax.make_mesh((len(devices),), ("data",), axis_types=(AxisType.Auto,))
    tree: dict[str, Any] = (
        {"x": jnp.ones((2,), dtype=jnp.float32)} if tree_kind == "arrays" else {"meta": "ok"}
    )
    with pytest.raises(ValueError, match="Could not find memory addressable by device"):
        offload_to_memory_kind(tree, mesh, memory_kind=kind)


def test_supports_pinned_host_handles_unavailable_or_empty_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """supports_pinned_host returns False when backend enumeration fails or is empty."""
    monkeypatch.setattr(
        "substrax.devices.placement.visible_devices",
        lambda: (_ for _ in ()).throw(RuntimeError("backend unavailable")),
    )
    assert supports_pinned_host() is False

    monkeypatch.setattr("substrax.devices.placement.visible_devices", list)
    assert supports_pinned_host() is False
