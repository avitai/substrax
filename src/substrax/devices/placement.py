"""Device placement utilities for JAX distributed training.

This module provides utilities for explicit device placement of JAX arrays and
PyTrees, enabling efficient data distribution across accelerators.

Key Features:

- Explicit device placement with jax.device_put
- Hardware-aware batch size recommendations
- PyTree-aware device placement
- Hardware detection and batch size validation

Note:
    Performance Guidelines (per JAX guide):

    - TPU v5e: Critical batch size >= 240 for optimal throughput
    - H100 GPU: Critical batch size >= 298 for optimal throughput
    - Always use explicit device placement for data pipeline outputs

Example:
    ```python
    from substrax.devices import DevicePlacement

    placement = DevicePlacement()
    data = jnp.ones((256, 224, 224, 3))
    placed = placement.place_on_device(data, jax.devices()[0])  # Place on device
    ```

    To split a batch across a mesh, use ``substrax.spmd.place_batch_on_shards``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Literal

import jax
import numpy as np
from jax.sharding import make_single_device_sharding, Mesh, NamedSharding, PartitionSpec

from substrax.devices.info import DeviceLike, visible_devices
from substrax.typing import PyTree


logger = logging.getLogger(__name__)


class HardwareType(Enum):
    """Enumeration of supported hardware types."""

    TPU_V5E = "tpu_v5e"
    TPU_V5P = "tpu_v5p"
    TPU_V4 = "tpu_v4"
    H100 = "h100"
    A100 = "a100"
    V100 = "v100"
    CPU = "cpu"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class BatchSizeRecommendation:
    """Hardware-specific batch size recommendations.

    Attributes:
        min_batch_size: Minimum batch size for reasonable efficiency.
        optimal_batch_size: Optimal batch size for peak throughput.
        critical_batch_size: Critical batch size for reaching roofline (per JAX guide).
        max_memory_batch_size: Maximum batch size before OOM (estimate).
        notes: Additional notes about the recommendation.
    """

    min_batch_size: int
    optimal_batch_size: int
    critical_batch_size: int
    max_memory_batch_size: int | None = None
    notes: str = ""


# Hardware-specific batch size recommendations per JAX performance guide
_BATCH_SIZE_RECOMMENDATIONS: dict[HardwareType, BatchSizeRecommendation] = {
    HardwareType.TPU_V5E: BatchSizeRecommendation(
        min_batch_size=64,
        optimal_batch_size=256,
        critical_batch_size=240,
        notes="Critical batch size for reaching roofline on TPU v5e.",
    ),
    HardwareType.TPU_V5P: BatchSizeRecommendation(
        min_batch_size=128,
        optimal_batch_size=512,
        critical_batch_size=480,
        notes="Higher throughput variant, benefits from larger batches.",
    ),
    HardwareType.TPU_V4: BatchSizeRecommendation(
        min_batch_size=64,
        optimal_batch_size=256,
        critical_batch_size=192,
        notes="Similar characteristics to TPU v5e but slightly lower critical batch.",
    ),
    HardwareType.H100: BatchSizeRecommendation(
        min_batch_size=64,
        optimal_batch_size=320,
        critical_batch_size=298,
        notes="Critical batch size for reaching roofline on H100.",
    ),
    HardwareType.A100: BatchSizeRecommendation(
        min_batch_size=32,
        optimal_batch_size=256,
        critical_batch_size=240,
        notes="A100 80GB variant. 40GB variant may need smaller batches.",
    ),
    HardwareType.V100: BatchSizeRecommendation(
        min_batch_size=16,
        optimal_batch_size=128,
        critical_batch_size=96,
        notes="Older generation, memory-limited on 16GB variant.",
    ),
    HardwareType.CPU: BatchSizeRecommendation(
        min_batch_size=1,
        optimal_batch_size=32,
        critical_batch_size=16,
        notes="CPU is memory-bandwidth bound, smaller batches often sufficient.",
    ),
    HardwareType.UNKNOWN: BatchSizeRecommendation(
        min_batch_size=32,
        optimal_batch_size=128,
        critical_batch_size=64,
        notes="Conservative defaults for unknown hardware.",
    ),
}


class DevicePlacement:
    """Utility class for explicit device placement of JAX arrays.

    This class provides methods for placing arrays on specific devices,
    distributing batches across devices using sharding, and providing
    hardware-aware batch size recommendations.

    Example:
        ```python
        placement = DevicePlacement()
        data = jnp.ones((4, 8))
        gpu_data = placement.place_on_device(data, jax.devices("gpu")[0])  # Place on first GPU
        rec = placement.get_batch_size_recommendation()  # Get batch size recommendation
        print(f"Optimal batch: {rec.optimal_batch_size}")
        ```
    """

    def __init__(self, default_device: DeviceLike | None = None) -> None:
        """Initialize DevicePlacement.

        Args:
            default_device: Default device to use when none is specified.
                If None, lazily resolves to jax.devices()[0] on first access.
        """
        self._default_device: DeviceLike | None = default_device
        self._hardware_type_cache: HardwareType | None = None

    @property
    def default_device(self) -> DeviceLike:
        """Get the default device, lazily resolving on first access."""
        if self._default_device is None:
            self._default_device = visible_devices()[0]
        return self._default_device

    def _detect_hardware_type(self) -> HardwareType:
        """Detect the hardware type from available devices.

        Returns:
            HardwareType enum value.
        """
        devices = visible_devices()
        if not devices:
            return HardwareType.UNKNOWN

        device = devices[0]
        platform = device.platform.lower()
        device_kind = str(device.device_kind).lower() if device.device_kind else ""

        if platform == "tpu":
            return self._detect_tpu_type(device_kind)

        if platform in {"gpu", "cuda"}:
            return self._detect_gpu_type(device_kind)

        if platform == "cpu":
            return HardwareType.CPU

        return HardwareType.UNKNOWN

    def _detect_tpu_type(self, device_kind: str) -> HardwareType:
        """Detect TPU generation from device kind."""
        if "v5e" in device_kind or "v5 lite" in device_kind:
            return HardwareType.TPU_V5E
        if "v5p" in device_kind:
            return HardwareType.TPU_V5P
        if "v4" in device_kind:
            return HardwareType.TPU_V4
        return HardwareType.TPU_V4

    def _detect_gpu_type(self, device_kind: str) -> HardwareType:
        """Detect GPU generation from device kind."""
        if "h100" in device_kind:
            return HardwareType.H100
        if "a100" in device_kind:
            return HardwareType.A100
        if "v100" in device_kind:
            return HardwareType.V100
        return HardwareType.A100

    def place_on_device(
        self,
        data: PyTree,
        device: DeviceLike | None = None,
    ) -> PyTree:
        """Place data on a specific device.

        This uses jax.device_put for explicit device placement, ensuring
        data is transferred to the target device.

        Args:
            data: PyTree of JAX arrays to place on device.
            device: Target device. If None, uses the default device.

        Returns:
            PyTree with arrays placed on the specified device.

        Example:
            ```python
            data = {"images": jnp.ones((4, 28, 28, 3))}
            gpu_data = placement.place_on_device(data, jax.devices("gpu")[0])
            ```
        """
        device = device or self.default_device
        sharding = make_single_device_sharding(device)
        return jax.device_put(data, sharding)

    def replicate_across_devices(
        self,
        data: PyTree,
        devices: Sequence[DeviceLike] | None = None,
    ) -> PyTree:
        """Replicate data across all specified devices.

        Creates a copy of the data on each device, useful for broadcasting
        model weights or constants.

        Args:
            data: PyTree of JAX arrays to replicate.
            devices: List of devices to replicate to. If None, uses all devices.

        Returns:
            PyTree with arrays replicated across devices.
        """
        if devices is None:
            devices = visible_devices()

        # Create a mesh with a single replicated dimension
        mesh = Mesh(np.array(devices), axis_names=("replica",))
        sharding = NamedSharding(mesh, PartitionSpec(None))  # Replicated
        return jax.device_put(data, sharding)

    def shard_batch_dim(
        self,
        data: PyTree,
        mesh: Mesh,
        batch_axis: int = 0,
        mesh_axis: str = "data",
    ) -> PyTree:
        """Shard data along the batch dimension.

        This is the most common sharding pattern for data-parallel training,
        where each device processes a slice of the batch.

        Args:
            data: PyTree of JAX arrays to shard.
            mesh: Device mesh to shard across.
            batch_axis: The axis index representing the batch dimension.
            mesh_axis: The mesh axis name to shard along.

        Returns:
            PyTree with arrays sharded along the batch dimension.
        """

        def create_pspec(leaf: object) -> PartitionSpec | None:
            """Create appropriate PartitionSpec for a leaf."""
            if not isinstance(leaf, jax.Array):
                return None
            ndim = len(leaf.shape)
            if ndim == 0:
                return PartitionSpec()  # Scalar, replicate
            # Create spec with mesh_axis at batch_axis position
            axes: list[str | None] = [None] * ndim
            if batch_axis < ndim:
                axes[batch_axis] = mesh_axis
            return PartitionSpec(*axes)

        # Get leaf structure and create shardings
        leaves, treedef = jax.tree.flatten(data)
        pspecs = [create_pspec(leaf) for leaf in leaves]
        shardings = [NamedSharding(mesh, pspec) if pspec is not None else None for pspec in pspecs]

        # Apply sharding to each leaf
        sharded_leaves = [
            jax.device_put(leaf, sharding) if sharding is not None else leaf
            for leaf, sharding in zip(leaves, shardings, strict=True)
        ]

        return jax.tree.unflatten(treedef, sharded_leaves)

    def get_batch_size_recommendation(
        self,
        hardware_type: HardwareType | None = None,
    ) -> BatchSizeRecommendation:
        """Get batch size recommendation for the current hardware.

        Args:
            hardware_type: Override hardware type. If None, uses detected type.

        Returns:
            BatchSizeRecommendation with hardware-specific values.
        """
        hw_type = hardware_type or self.hardware_type
        return _BATCH_SIZE_RECOMMENDATIONS.get(
            hw_type, _BATCH_SIZE_RECOMMENDATIONS[HardwareType.UNKNOWN]
        )

    def validate_batch_size(
        self,
        batch_size: int,
        warn_suboptimal: bool = True,
    ) -> tuple[bool, str]:
        """Validate batch size against hardware recommendations.

        Args:
            batch_size: The batch size to validate.
            warn_suboptimal: Whether to warn for suboptimal (but valid) sizes.

        Returns:
            Tuple of (is_valid, message).
        """
        rec = self.get_batch_size_recommendation()

        if batch_size < rec.min_batch_size:
            return (
                False,
                f"Batch size {batch_size} is below minimum recommended {rec.min_batch_size} "
                f"for {self.hardware_type.value}. Performance will be significantly degraded.",
            )

        if batch_size < rec.critical_batch_size and warn_suboptimal:
            return (
                True,
                f"Batch size {batch_size} is below critical size {rec.critical_batch_size} "
                f"for {self.hardware_type.value}. Consider increasing for optimal throughput.",
            )

        if batch_size >= rec.optimal_batch_size:
            return True, f"Batch size {batch_size} is optimal for {self.hardware_type.value}."

        return True, f"Batch size {batch_size} is acceptable for {self.hardware_type.value}."

    @property
    def hardware_type(self) -> HardwareType:
        """Get the detected hardware type, lazily resolving on first access."""
        if self._hardware_type_cache is None:
            self._hardware_type_cache = self._detect_hardware_type()
        return self._hardware_type_cache

    @property
    def num_devices(self) -> int:
        """Get the number of available devices."""
        return len(jax.devices())


def place_on_device(data: PyTree, device: DeviceLike | None = None) -> PyTree:
    """Convenience function for placing data on a device.

    Args:
        data: PyTree of JAX arrays.
        device: Target device. If None, uses first available device.

    Returns:
        PyTree with arrays on the specified device.
    """
    placement = DevicePlacement(device)
    return placement.place_on_device(data, device)


def get_batch_size_recommendation(
    hardware_type: HardwareType | None = None,
) -> BatchSizeRecommendation:
    """Get batch size recommendation for current or specified hardware.

    Args:
        hardware_type: Hardware type to get recommendation for.

    Returns:
        BatchSizeRecommendation with hardware-specific values.
    """
    placement = DevicePlacement()
    return placement.get_batch_size_recommendation(hardware_type)


RematOffloadMode = Literal["state", "dots"]
RematPolicy = Callable[..., bool]


def supports_pinned_host(device: DeviceLike | None = None) -> bool:
    """Return whether ``device`` (or the first visible device) supports ``pinned_host`` memory.

    Args:
        device: Optional JAX device to inspect; defaults to ``visible_devices()[0]``.

    Returns:
        ``True`` if ``"pinned_host"`` appears in the device's addressable memory kinds,
        or ``False`` if no backend/device is available.
    """
    if device is None:
        try:
            devices = visible_devices()
        except RuntimeError:
            return False
        if not devices:
            return False
        target: DeviceLike = devices[0]
    else:
        target = device
    memories = getattr(target, "addressable_memories", lambda: ())()
    return any(getattr(mem, "kind", None) == "pinned_host" for mem in memories)


def _validate_memory_kind(mesh: Mesh, memory_kind: str) -> None:
    """Validate that ``memory_kind`` is supported by local devices in ``mesh``."""
    if not memory_kind:
        raise ValueError(f"memory_kind must be a non-empty string, got {memory_kind!r}")
    local_devices = getattr(mesh, "local_devices", None)
    sample_device = local_devices[0] if local_devices else mesh.devices.flat[0]
    memories = getattr(sample_device, "addressable_memories", lambda: ())()
    available = {getattr(mem, "kind", None) for mem in memories}
    if available and memory_kind not in available:
        raise ValueError(
            f"memory_kind {memory_kind!r} is not supported on {sample_device}; "
            f"available: {sorted(k for k in available if k is not None)}"
        )


def build_remat_offload_policy(
    *,
    mode: RematOffloadMode = "state",
    checkpoint_names: Sequence[str] = ("carry",),
    save_names: Sequence[str] = (),
    offload_src: str = "device",
    offload_dst: str = "pinned_host",
) -> RematPolicy:
    """Build a ``jax.checkpoint`` policy streaming saved intermediates to ``offload_dst``.

    Falls back gracefully to on-device saving (``save_only_these_names`` or
    ``dots_with_no_batch_dims_saveable``) when ``offload_dst == "pinned_host"`` is not
    supported on the current backend (e.g., CPU-only hosts).

    Args:
        mode: ``"state"`` to offload named checkpoints or ``"dots"`` to offload unbatched dots.
        checkpoint_names: Checkpoint names eligible for offloading when ``mode="state"``.
        save_names: Checkpoint names kept on device when ``mode="state"``.
        offload_src: Source memory kind (typically ``"device"``).
        offload_dst: Destination memory kind (typically ``"pinned_host"``).

    Returns:
        A ``jax.checkpoint`` policy callable.

    Raises:
        ValueError: If ``mode`` is invalid, both name sequences are empty, or they overlap.
    """
    if mode not in ("state", "dots"):
        raise ValueError(f"mode must be 'state' or 'dots', got {mode!r}")
    has_pinned = offload_dst != "pinned_host" or supports_pinned_host()
    if mode == "dots":
        if not has_pinned:
            return jax.checkpoint_policies.dots_with_no_batch_dims_saveable
        return jax.checkpoint_policies.offload_dot_with_no_batch_dims(offload_src, offload_dst)
    offload_tuple = tuple(checkpoint_names)
    save_tuple = tuple(save_names)
    if not offload_tuple and not save_tuple:
        raise ValueError("checkpoint_names and save_names cannot both be empty when mode='state'")
    if not set(save_tuple).isdisjoint(offload_tuple):
        raise ValueError("save_names and checkpoint_names must be disjoint")
    if not has_pinned:
        return jax.checkpoint_policies.save_only_these_names(*save_tuple, *offload_tuple)
    return jax.checkpoint_policies.save_and_offload_only_these_names(
        names_which_can_be_saved=save_tuple,
        names_which_can_be_offloaded=offload_tuple,
        offload_src=offload_src,
        offload_dst=offload_dst,
    )


def offload_to_memory_kind[T](  # noqa: DOC502  # ValueError raised via _validate_memory_kind
    tree: T,
    mesh: Mesh,
    *,
    memory_kind: str = "pinned_host",
) -> T:
    """Place every ``jax.Array`` leaf in ``tree`` onto ``memory_kind`` preserving its sharding.

    Args:
        tree: Arbitrary PyTree whose ``jax.Array`` leaves are moved to ``memory_kind``.
        mesh: Target JAX device mesh used for validating ``memory_kind`` and placing unsharded
            leaves as replicated ``NamedSharding(mesh, PartitionSpec(), memory_kind=memory_kind)``.
        memory_kind: Target JAX memory kind (default ``"pinned_host"``).

    Returns:
        PyTree with identical structure and ``jax.Array`` leaves placed in ``memory_kind``.

    Raises:
        ValueError: If ``memory_kind`` is empty or unsupported by ``mesh`` devices.
    """
    _validate_memory_kind(mesh, memory_kind)

    def _move(leaf: object) -> object:
        if not isinstance(leaf, jax.Array):
            return leaf
        sharding = leaf.sharding
        if isinstance(sharding, NamedSharding):
            target = sharding.with_memory_kind(memory_kind)
        else:
            target = NamedSharding(mesh, PartitionSpec(), memory_kind=memory_kind)
        return jax.device_put(leaf, target)

    return jax.tree.map(_move, tree)
