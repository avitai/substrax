"""Serving specifications, endpoint handles, and provider protocols for remote inference services.

A :class:`ServingSpec` describes a long-running HTTP service (for example, an OpenAI-compatible
model server or a JAX scoring service) independent of the compute provider. Unlike
:class:`~substrax.compute.JobSpec`, :attr:`ServingSpec.runtime` defaults to ``None`` so non-JAX
serving workloads omit JAX and XLA environment configuration cleanly. Importing this module imports
neither JAX nor any provider SDK.
"""

from __future__ import annotations

import json
import math
import secrets
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, UTC
from enum import StrEnum
from pathlib import Path
from typing import Protocol, runtime_checkable

from substrax.compute.backend import default_state_dir
from substrax.compute.spec import check_name, check_unique, Mount, Resources
from substrax.records import dump_record, read_record, UNKNOWN_FIELDS_REFUSED
from substrax.runtime import JaxRuntime
from substrax.typing import JsonValue


SERVING_SPEC_VERSION = 1
"""The serving spec layout this release writes and reads."""
ENDPOINT_HANDLE_VERSION = 1
"""The endpoint handle layout this release writes and reads."""
_MAX_PORT = 65535


class EndpointState(StrEnum):
    """Lifecycle state of a deployed serving endpoint."""

    PROVISIONING = "provisioning"
    READY = "ready"
    DEGRADED = "degraded"
    SCALING = "scaling"
    FAILED = "failed"
    TERMINATED = "terminated"

    @property
    def is_final(self) -> bool:
        """Whether the endpoint has reached a terminal state."""
        return self in {EndpointState.FAILED, EndpointState.TERMINATED}


@dataclass(frozen=True, slots=True, kw_only=True)
class ReadinessProbe:
    """HTTP readiness check used by serving controllers to gate traffic to replicas.

    Attributes:
        path: Absolute HTTP path polled for readiness (must start with ``"/"``).
        initial_delay_seconds: Seconds to wait after container/process start before probing.
        timeout_seconds: Seconds before an individual probe request times out.
    """

    __pydantic_config__ = UNKNOWN_FIELDS_REFUSED

    path: str = "/health"
    initial_delay_seconds: int = 30
    timeout_seconds: int = 10

    def __post_init__(self) -> None:
        """Validate the readiness probe path and timing bounds.

        Raises:
            ValueError: If ``path`` does not start with ``"/"`` or a delay/timeout is not positive.
        """
        if not self.path.startswith("/"):
            msg = f"readiness path must start with '/', got {self.path!r}"
            raise ValueError(msg)
        if self.initial_delay_seconds < 1:
            msg = f"initial_delay_seconds must be at least 1, not {self.initial_delay_seconds}"
            raise ValueError(msg)
        if self.timeout_seconds < 1:
            msg = f"timeout_seconds must be at least 1, not {self.timeout_seconds}"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True, kw_only=True)
class ReplicaPolicy:
    """Autoscaling bounds and load target for a serving deployment.

    Attributes:
        min_replicas: Minimum replica count (``0`` enables scale-to-zero).
        max_replicas: Maximum replica count (at least ``1`` and ``>= min_replicas``).
        target_qps_per_replica: Target requests per second per replica for autoscaling, or ``None``.
        upscale_delay_seconds: Optional cooldown before scaling up, in seconds.
        downscale_delay_seconds: Optional cooldown before scaling down, in seconds.
    """

    __pydantic_config__ = UNKNOWN_FIELDS_REFUSED

    min_replicas: int = 0
    max_replicas: int = 1
    target_qps_per_replica: float | None = None
    upscale_delay_seconds: int | None = None
    downscale_delay_seconds: int | None = None

    def __post_init__(self) -> None:
        """Validate replica bounds, QPS target, and scaling delays.

        Raises:
            ValueError: If replica bounds, QPS target, or cooldown delays are out of range.
        """
        if self.min_replicas < 0:
            msg = f"min_replicas must be non-negative, not {self.min_replicas}"
            raise ValueError(msg)
        if self.max_replicas < 1:
            msg = f"max_replicas must be at least 1, not {self.max_replicas}"
            raise ValueError(msg)
        if self.min_replicas > self.max_replicas:
            msg = (
                f"min_replicas ({self.min_replicas}) cannot exceed "
                f"max_replicas ({self.max_replicas})"
            )
            raise ValueError(msg)
        _check_positive_optional("target_qps_per_replica", self.target_qps_per_replica)
        _check_non_negative_optional("upscale_delay_seconds", self.upscale_delay_seconds)
        _check_non_negative_optional("downscale_delay_seconds", self.downscale_delay_seconds)


def _check_positive_optional(label: str, value: float | None) -> None:
    if value is not None and not (math.isfinite(value) and value > 0):
        msg = f"{label} must be a positive finite number, not {value}"
        raise ValueError(msg)


def _check_non_negative_optional(label: str, value: int | None) -> None:
    if value is not None and value < 0:
        msg = f"{label} must be non-negative, not {value}"
        raise ValueError(msg)


@dataclass(frozen=True, slots=True, kw_only=True)
class ServicePolicy:
    """Traffic readiness and autoscaling policy for a serving deployment.

    Attributes:
        readiness: HTTP readiness probe configuration.
        replicas: Autoscaling replica bounds and load target.
    """

    __pydantic_config__ = UNKNOWN_FIELDS_REFUSED

    readiness: ReadinessProbe = field(default_factory=ReadinessProbe)
    replicas: ReplicaPolicy = field(default_factory=ReplicaPolicy)


@dataclass(frozen=True, slots=True, kw_only=True)
class ServingSpec:
    """A provider-neutral specification for a long-running HTTP inference service.

    Attributes:
        schema_version: The layout of this record; see :data:`SERVING_SPEC_VERSION`.
        name: The service's name, one path component such as ``"vllm-judge"``.
        command: The server command executed inside the synced environment.
        port: The TCP port the service listens on (``1``-``65535``).
        policy: Readiness probe and autoscaling replica policy.
        resources: Accelerator, CPU, and memory requirements per replica.
        extras: Optional dependency extras installed when syncing the project environment.
        runtime: Optional JAX runtime settings; ``None`` for non-JAX workloads.
        env: Environment variables exported for the server process.
        mounts: Named storage mounts attached to each replica.
    """

    __pydantic_config__ = UNKNOWN_FIELDS_REFUSED

    schema_version: int = SERVING_SPEC_VERSION
    name: str
    command: tuple[str, ...]
    port: int
    policy: ServicePolicy = field(default_factory=ServicePolicy)
    resources: Resources = field(default_factory=Resources)
    extras: tuple[str, ...] = ()
    runtime: JaxRuntime | None = None
    env: Mapping[str, str] = field(default_factory=dict)
    mounts: tuple[Mount, ...] = ()

    def __post_init__(self) -> None:
        """Validate the serving specification.

        Raises:
            ValueError: If the version, name, command, port, or mounts are invalid.
        """
        _check_serving_version(self.schema_version)
        check_name("service", self.name)
        if not self.command:
            msg = f"service {self.name!r} has an empty command"
            raise ValueError(msg)
        if not 1 <= self.port <= _MAX_PORT:
            msg = f"service {self.name!r} port must be in 1..{_MAX_PORT}, not {self.port}"
            raise ValueError(msg)
        check_unique("mount name", (mount.name for mount in self.mounts))
        check_unique("mount path", (mount.path for mount in self.mounts))


def read_serving_spec(data: Mapping[str, JsonValue]) -> ServingSpec:  # noqa: DOC502  # ValueErrors raised by _check_serving_version and read_record
    """Read a serving spec from its parsed JSON object.

    Args:
        data: The JSON object :func:`~substrax.records.dump_record` wrote.

    Returns:
        The validated serving spec.

    Raises:
        ValueError: If ``schema_version`` does not match :data:`SERVING_SPEC_VERSION`, or a field
            is missing, unknown, or invalid.
    """
    _check_serving_version(data.get("schema_version"))
    return read_record(ServingSpec, data)


@dataclass(frozen=True, slots=True, kw_only=True)
class EndpointHandle:
    """Everything needed to query or tear down a deployed serving endpoint.

    Attributes:
        schema_version: The layout of this record; see :data:`ENDPOINT_HANDLE_VERSION`.
        endpoint_id: Unique endpoint identifier across backends.
        backend: Name of the serving backend that owns this deployment.
        service: The :attr:`ServingSpec.name` deployed.
        project: The resolved project root submitted from.
        created_at: UTC timestamp when deployment started.
        url: Reachable endpoint URL when known, else ``None``.
        settings: Frozen backend configuration used for recovery and teardown.
        details: Provider-specific identifiers such as ``service_name`` and ``request_id``.
    """

    __pydantic_config__ = UNKNOWN_FIELDS_REFUSED

    schema_version: int = ENDPOINT_HANDLE_VERSION
    endpoint_id: str
    backend: str
    service: str
    project: str
    created_at: datetime
    url: str | None = None
    settings: Mapping[str, JsonValue] = field(default_factory=dict)
    details: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True, kw_only=True)
class StoredEndpoints:
    """Readable endpoint handles and unreadable files held by an :class:`EndpointStore`.

    Attributes:
        handles: Readable endpoint handles, newest first.
        unreadable: Unreadable JSON files mapped to their parse/version error messages.
    """

    handles: tuple[EndpointHandle, ...]
    unreadable: Mapping[Path, str]


@runtime_checkable
class ServingBackend(Protocol):
    """A compute provider that deploys, monitors, and tears down serving endpoints."""

    name: str
    """The name the serving backend is registered under."""

    def deploy(self, spec: ServingSpec, *, project: Path) -> EndpointHandle:
        """Deploy ``spec`` from ``project`` and return its endpoint handle."""
        ...

    def status(self, handle: EndpointHandle) -> EndpointState:
        """Return the current lifecycle state of ``handle``."""
        ...

    def endpoint_url(self, handle: EndpointHandle) -> str | None:
        """Return the reachable HTTP endpoint URL for ``handle``, or ``None`` if unavailable."""
        ...

    def teardown(self, handle: EndpointHandle) -> None:
        """Tear down the deployed endpoint and release its cloud resources."""
        ...


def new_endpoint_id(service: str) -> str:
    """Name a new endpoint deployment by UTC timestamp and a random hex suffix.

    Args:
        service: The service's name.

    Returns:
        A unique identifier such as ``vllm-judge-20261203T120000Z-3f9a1c``.
    """
    return f"{service}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{secrets.token_hex(3)}"


class EndpointStore:
    """Atomic JSON file store for deployed :class:`EndpointHandle` records."""

    def __init__(self, root: Path | None = None) -> None:
        """Keep endpoint handles under ``root``.

        Args:
            root: Storage directory; defaults to ``default_state_dir() / "compute" / "endpoints"``.
        """
        self.root = root or default_state_dir() / "compute" / "endpoints"

    def save(self, handle: EndpointHandle) -> None:
        """Atomically persist ``handle`` to disk.

        Args:
            handle: Endpoint handle to write.
        """
        self.root.mkdir(parents=True, exist_ok=True)
        partial = self.root / f".{handle.endpoint_id}.partial"
        partial.write_text(json.dumps(dump_record(handle), indent=2) + "\n", encoding="utf-8")
        partial.replace(self._path(handle.endpoint_id))

    def load(self, endpoint_id: str) -> EndpointHandle:
        """Read one endpoint handle by identifier.

        Args:
            endpoint_id: The endpoint identifier.

        Returns:
            The stored handle.

        Raises:
            KeyError: If no handle exists for ``endpoint_id``.
        """
        path = self._path(endpoint_id)
        if not path.is_file():
            msg = f"no endpoint {endpoint_id!r} in {self.root}"
            raise KeyError(msg)
        return _read_endpoint_handle(path)

    def read_all(self) -> StoredEndpoints:
        """Read all endpoint handles, newest first, isolating unreadable records.

        Returns:
            Readable handles and unreadable record diagnostics.
        """
        handles: list[EndpointHandle] = []
        unreadable: dict[Path, str] = {}
        for path in sorted(self.root.glob("*.json")) if self.root.is_dir() else []:
            try:
                handles.append(_read_endpoint_handle(path))
            except ValueError as error:
                unreadable[path] = str(error)
        handles.sort(key=lambda handle: handle.created_at, reverse=True)
        return StoredEndpoints(handles=tuple(handles), unreadable=unreadable)

    def _path(self, endpoint_id: str) -> Path:
        return self.root / f"{endpoint_id}.json"


def _check_serving_version(version: object) -> None:
    if version != SERVING_SPEC_VERSION:
        msg = (
            f"serving spec version {version!r} is not the version this substrax reads "
            f"({SERVING_SPEC_VERSION})"
        )
        raise ValueError(msg)


def _read_endpoint_handle(path: Path) -> EndpointHandle:
    data = json.loads(path.read_text(encoding="utf-8"))
    version = data.get("schema_version") if isinstance(data, dict) else None
    if version != ENDPOINT_HANDLE_VERSION:
        msg = (
            f"endpoint handle version {version} cannot be read; "
            f"this substrax reads {ENDPOINT_HANDLE_VERSION}"
        )
        raise ValueError(msg)
    return read_record(EndpointHandle, data)
