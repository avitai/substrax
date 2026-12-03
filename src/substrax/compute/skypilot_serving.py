"""The ``skypilot`` serving backend: deploys HTTP inference services via SkyPilot ``sky.serve``.

Reuses :class:`~substrax.compute.skypilot_backend.SkyPilotSettings` and the isolated
``substrax/compute/sky_sdk.py`` interpreter bridge so the scientific environment never imports
SkyPilot or JAX at import time. Multi-cloud provisioning (GCP, AWS, RunPod, Lambda, Kubernetes,
Vast.ai, and other SkyPilot-supported clouds) is delegated to SkyPilot's native ``sky.serve``
controller rather than duplicating provider-specific REST clients.
"""

from __future__ import annotations

import json
import shlex
from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime, UTC
from pathlib import Path

from substrax.compute import skypilot_transports as transports
from substrax.compute.backend import backend_state_dir
from substrax.compute.serving import (
    EndpointHandle,
    EndpointState,
    new_endpoint_id,
    ServingSpec,
)
from substrax.compute.skypilot_backend import (
    NAME,
    sky_bridge,
    sky_cluster_name,
    sky_resources_for,
    sky_uv_run_script,
    sky_uv_setup_script,
    SkyPilotSettings,
)
from substrax.records import dump_record, read_record
from substrax.runtime.environment import runtime_environment
from substrax.typing import JsonValue


_SERVE_STATES: dict[str, EndpointState] = {
    "INITIALIZING": EndpointState.PROVISIONING,
    "NO_REPLICA": EndpointState.PROVISIONING,
    "PROVISIONING": EndpointState.PROVISIONING,
    "STARTING": EndpointState.PROVISIONING,
    "READY": EndpointState.READY,
    "SCALING": EndpointState.SCALING,
    "FAILED": EndpointState.FAILED,
    "FAILED_CLEANUP": EndpointState.FAILED,
    "FAILED_INITIAL_DELAY": EndpointState.FAILED,
    "FAILED_PROBING": EndpointState.DEGRADED,
    "FAILED_PROVISION": EndpointState.FAILED,
    "FAILED_SETUP": EndpointState.FAILED,
    "SHUTTING_DOWN": EndpointState.TERMINATED,
    "TERMINATED": EndpointState.TERMINATED,
}


class SkyPilotServingBackend:
    """Deploys and manages HTTP endpoints through SkyPilot ``sky.serve`` in its own interpreter."""

    name = NAME

    def __init__(self, settings: Mapping[str, JsonValue]) -> None:  # noqa: DOC502  # read_record raises ValueError/ValidationError
        """Read and freeze the serving backend's SkyPilot settings.

        Args:
            settings: Settings table compatible with :class:`SkyPilotSettings`.

        Raises:
            ValueError: If any setting is unknown or invalid.
        """
        chosen = read_record(SkyPilotSettings, settings)
        self._services = backend_state_dir(chosen.state_dir, f"{NAME}-serve").resolve()
        self._settings = replace(chosen, state_dir=str(self._services.parent.parent))

    def deploy(self, spec: ServingSpec, *, project: Path) -> EndpointHandle:
        """Stage a SkyServe YAML file, record the intent/receipt, and start the service.

        Args:
            spec: The serving specification.
            project: The project root synced as the service workdir.

        Returns:
            The deployed endpoint handle.
        """
        endpoint_id = new_endpoint_id(spec.name)
        service_name = sky_cluster_name(endpoint_id)
        service_dir = self._services / endpoint_id
        service_dir.mkdir(parents=True)
        resolved_project = project.resolve()
        spec_path = service_dir / "serving_spec.json"
        spec_path.write_text(json.dumps(dump_record(spec), indent=2), encoding="utf-8")
        yaml_path = service_dir / "service.yaml"
        yaml_content = self.service_spec_for(
            spec, project=resolved_project, service_name=service_name
        )
        yaml_path.write_text(json.dumps(yaml_content, indent=2), encoding="utf-8")
        launched = json.loads(
            self._sdk(
                "serve-up",
                service_name,
                str(yaml_path),
                str(service_dir / "request.json"),
            )
        )
        endpoint = str(launched.get("endpoint") or "") or None
        return EndpointHandle(
            endpoint_id=endpoint_id,
            backend=NAME,
            service=spec.name,
            project=str(resolved_project),
            created_at=datetime.now(UTC),
            url=endpoint,
            settings=dump_record(self._settings),
            details={
                "service_name": service_name,
                "request_id": str(launched["request_id"]),
            },
        )

    def status(self, handle: EndpointHandle) -> EndpointState:  # noqa: DOC502  # _serve_state raises ValueError
        """Return the current lifecycle state of ``handle`` from ``sky.serve.status``.

        Args:
            handle: The deployed endpoint handle.

        Returns:
            Current endpoint state (``TERMINATED`` if SkyServe reports no active service record).

        Raises:
            ValueError: If SkyServe reports an unrecognized status string.
        """
        record = self._find_service_record(handle)
        if record is None:
            return EndpointState.TERMINATED
        return _serve_state(str(record["status"]))

    def endpoint_url(self, handle: EndpointHandle) -> str | None:
        """Return the active endpoint URL for ``handle``, or ``None`` if not live.

        Args:
            handle: The deployed endpoint handle.

        Returns:
            HTTP endpoint URL if reported by SkyServe, else ``None``.
        """
        record = self._find_service_record(handle)
        if record is None:
            return None
        endpoint = str(record.get("endpoint") or "")
        return endpoint or None

    def teardown(self, handle: EndpointHandle) -> None:
        """Tear down the SkyServe deployment named in ``handle``.

        Args:
            handle: The deployed endpoint handle.
        """
        self._sdk("serve-down", handle.details["service_name"])

    def service_spec_for(
        self, spec: ServingSpec, *, project: Path, service_name: str
    ) -> dict[str, JsonValue]:
        """Build the SkyPilot ``sky.serve`` YAML structure for ``spec``.

        Args:
            spec: The serving specification.
            project: Resolved project root synced as workdir.
            service_name: Owned SkyServe service name.

        Returns:
            JSON-serializable SkyPilot service specification dictionary.
        """
        resources = sky_resources_for(spec.resources, self._settings)
        resources["ports"] = spec.port
        replicas = spec.policy.replicas
        readiness = spec.policy.readiness
        replica_policy: dict[str, JsonValue] = {
            "min_replicas": replicas.min_replicas,
            "max_replicas": replicas.max_replicas,
        }
        if replicas.target_qps_per_replica is not None:
            replica_policy["target_qps_per_replica"] = replicas.target_qps_per_replica
        if replicas.upscale_delay_seconds is not None:
            replica_policy["upscale_delay_seconds"] = replicas.upscale_delay_seconds
        if replicas.downscale_delay_seconds is not None:
            replica_policy["downscale_delay_seconds"] = replicas.downscale_delay_seconds
        service_block: dict[str, JsonValue] = {
            "readiness_probe": {
                "path": readiness.path,
                "initial_delay_seconds": readiness.initial_delay_seconds,
                "timeout_seconds": readiness.timeout_seconds,
            },
            "replica_policy": replica_policy,
        }
        envs: dict[str, JsonValue] = {str(k): str(v) for k, v in spec.env.items()}
        if spec.runtime is not None:
            for key, value in runtime_environment(spec.runtime, spec.env).items():
                envs[key] = value
        payload: dict[str, JsonValue] = {
            "name": service_name,
            "workdir": str(project),
            "service": service_block,
            "resources": resources,
            "envs": envs,
            "setup": sky_uv_setup_script(self._settings.setup_commands, spec.extras),
            "run": sky_uv_run_script(shlex.join(spec.command)),
        }
        if spec.mounts:
            payload["file_mounts"] = {mount.path: mount.name for mount in spec.mounts}
        return payload

    def _find_service_record(self, handle: EndpointHandle) -> dict[str, str] | None:
        service_name = handle.details["service_name"]
        records: list[dict[str, str]] = json.loads(self._sdk("serve-status", service_name))
        for record in records:
            if record.get("name") == service_name:
                return record
        return None

    def _sdk(self, *arguments: str) -> str:
        return transports.run_tool([*sky_bridge(self._settings), *arguments])


def _serve_state(status: str) -> EndpointState:
    if status not in _SERVE_STATES:
        msg = f"Unknown SkyServe service status: {status}"
        raise ValueError(msg)
    return _SERVE_STATES[status]
