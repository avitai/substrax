"""Device information and device placement."""

from substrax.devices.info import (
    detect_devices,
    DeviceInfo,
    DeviceKind,
    DeviceLike,
    GPUUnavailableError,
    require_gpu,
    visible_devices,
)
from substrax.devices.placement import (
    BatchSizeRecommendation,
    build_remat_offload_policy,
    DevicePlacement,
    get_batch_size_recommendation,
    HardwareType,
    offload_to_memory_kind,
    place_on_device,
    RematOffloadMode,
    RematPolicy,
    supports_pinned_host,
)


__all__ = [
    "BatchSizeRecommendation",
    "DeviceInfo",
    "DeviceKind",
    "DeviceLike",
    "DevicePlacement",
    "GPUUnavailableError",
    "HardwareType",
    "RematOffloadMode",
    "RematPolicy",
    "build_remat_offload_policy",
    "detect_devices",
    "get_batch_size_recommendation",
    "offload_to_memory_kind",
    "place_on_device",
    "require_gpu",
    "supports_pinned_host",
    "visible_devices",
]
