"""Tests for ServingSpec, EndpointHandle, EndpointStore, and SkyPilotServingBackend."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, UTC
from pathlib import Path

import pytest

from substrax.compute import (
    Accelerator,
    EndpointHandle,
    EndpointState,
    Mount,
    MountAccess,
    read_serving_spec,
    ReadinessProbe,
    ReplicaPolicy,
    Resources,
    ServicePolicy,
    SERVING_SPEC_VERSION,
    ServingBackend,
    ServingSpec,
)
from substrax.compute.serving import ENDPOINT_HANDLE_VERSION, EndpointStore
from substrax.compute.skypilot_serving import SkyPilotServingBackend
from substrax.records import dump_record
from substrax.runtime import JaxRuntime


def test_serving_spec_round_trip_and_non_jax_default() -> None:
    """ServingSpec defaults runtime=None for non-JAX servers and round-trips through JSON."""
    spec = ServingSpec(
        name="vllm-judge",
        command=("vllm", "serve", "Qwen/Qwen3-32B", "--port", "8000"),
        port=8000,
        policy=ServicePolicy(
            readiness=ReadinessProbe(path="/health", initial_delay_seconds=60, timeout_seconds=15),
            replicas=ReplicaPolicy(
                min_replicas=0,
                max_replicas=4,
                target_qps_per_replica=2.5,
                upscale_delay_seconds=60,
                downscale_delay_seconds=300,
            ),
        ),
        resources=Resources(
            accelerator=Accelerator(kind="A100-80GB", count=1),
            cpu=8.0,
            memory_mib=65536,
        ),
        env={"VLLM_LOGGING_LEVEL": "INFO"},
        mounts=(Mount(name="weights", path="/mnt/weights", access=MountAccess.READ_ONLY),),
    )
    assert spec.schema_version == SERVING_SPEC_VERSION
    assert spec.runtime is None
    restored = read_serving_spec(dump_record(spec))
    assert restored == spec


def test_serving_spec_refuses_unknown_fields_and_bad_values() -> None:
    """Unknown fields, wrong schema versions, and invalid ports/probes/replicas are rejected."""
    valid = dump_record(
        ServingSpec(name="svc", command=("python", "-m", "http.server", "8000"), port=8000)
    )
    assert isinstance(valid, dict)
    with pytest.raises(ValueError, match=r"Extra inputs|unexpected"):
        read_serving_spec({**valid, "unexpected_field": 1})
    with pytest.raises(ValueError, match="serving spec version"):
        read_serving_spec({**valid, "schema_version": 999})
    with pytest.raises(ValueError, match="empty command"):
        ServingSpec(name="svc", command=(), port=8000)
    with pytest.raises(ValueError, match="port"):
        ServingSpec(name="svc", command=("srv",), port=70000)
    with pytest.raises(ValueError, match="readiness path"):
        ReadinessProbe(path="health")
    with pytest.raises(ValueError, match="min_replicas"):
        ReplicaPolicy(min_replicas=3, max_replicas=2)
    with pytest.raises(ValueError, match="max_replicas"):
        ReplicaPolicy(min_replicas=0, max_replicas=0)
    with pytest.raises(ValueError, match="target_qps_per_replica"):
        ReplicaPolicy(target_qps_per_replica=0.0)


def test_endpoint_state_and_store_round_trip(tmp_path: Path) -> None:
    """EndpointStore writes atomically, reads newest first, and isolates unreadable records."""
    assert EndpointState.TERMINATED.is_final
    assert EndpointState.FAILED.is_final
    assert not EndpointState.READY.is_final
    assert not EndpointState.PROVISIONING.is_final

    store = EndpointStore(tmp_path / "endpoints")
    handle = EndpointHandle(
        endpoint_id="vllm-20261203T000000Z-abc123",
        backend="skypilot",
        service="vllm-judge",
        project=str(tmp_path),
        created_at=datetime(2026, 12, 3, tzinfo=UTC),
        url="http://127.0.0.1:30001",
        settings={"infra": "gcp"},
        details={"service_name": "sx-vllm-20261203t000000z-abc123"},
    )
    store.save(handle)
    assert store.load(handle.endpoint_id) == handle

    bad = store.root / "corrupt.json"
    bad.write_text(json.dumps({"schema_version": ENDPOINT_HANDLE_VERSION + 1}), encoding="utf-8")
    stored = store.read_all()
    assert stored.handles == (handle,)
    assert bad in stored.unreadable


def test_serving_modules_import_without_jax_or_sky() -> None:
    """Importing compute serving surfaces pulls neither jax nor sky."""
    script = (
        "import sys; "
        "import substrax.compute, substrax.compute.serving, "
        "substrax.compute.skypilot_serving, substrax.compute.sky_sdk; "
        "assert 'jax' not in sys.modules, 'jax imported'; "
        "assert 'sky' not in sys.modules, 'sky imported'"
    )
    proc = subprocess.run(  # noqa: S603 - fixed sys.executable import probe
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_skypilot_serving_spec_generation_with_and_without_runtime(tmp_path: Path) -> None:
    """service_spec_for emits sky.serve YAML and adds JAX env vars only when runtime is set."""
    backend = SkyPilotServingBackend(
        {
            "state_dir": str(tmp_path / "state"),
            "copy": {"sources": {"weights": str(tmp_path / "weights")}},
            "infra": "gcp",
            "use_spot": True,
            "sky_python": sys.executable,
        }
    )
    assert isinstance(backend, ServingBackend)

    non_jax_spec = ServingSpec(
        name="sglang-judge",
        command=("python", "-m", "sglang.launch_server", "--port", "8000"),
        port=8000,
        policy=ServicePolicy(
            replicas=ReplicaPolicy(min_replicas=0, max_replicas=2, target_qps_per_replica=4.0),
        ),
        resources=Resources(accelerator=Accelerator(kind="L4", count=1), cpu=4.0, memory_mib=16384),
        env={"MODEL_ID": "Qwen/Qwen3-32B"},
    )
    yaml_non_jax = backend.service_spec_for(
        non_jax_spec, project=tmp_path, service_name="sx-sglang-1"
    )
    assert yaml_non_jax["service"] == {
        "readiness_probe": {
            "path": "/health",
            "initial_delay_seconds": 30,
            "timeout_seconds": 10,
        },
        "replica_policy": {
            "min_replicas": 0,
            "max_replicas": 2,
            "target_qps_per_replica": 4.0,
        },
    }
    assert yaml_non_jax["resources"] == {
        "use_spot": True,
        "accelerators": "L4:1",
        "cpus": "4+",
        "memory": "16384MB+",
        "infra": "gcp",
        "ports": 8000,
    }
    envs_non_jax = yaml_non_jax["envs"]
    assert isinstance(envs_non_jax, dict)
    assert envs_non_jax == {"MODEL_ID": "Qwen/Qwen3-32B"}

    jax_spec = ServingSpec(
        name="jax-scorer",
        command=("python", "-m", "scorer.serve"),
        port=8080,
        runtime=JaxRuntime(enable_x64=True, preallocate=False),
    )
    yaml_jax = backend.service_spec_for(jax_spec, project=tmp_path, service_name="sx-jax-1")
    envs_jax = yaml_jax["envs"]
    assert isinstance(envs_jax, dict)
    assert envs_jax["JAX_ENABLE_X64"] == "true"
    assert envs_jax["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"


def test_skypilot_serving_backend_deploy_status_url_and_teardown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SkyPilotServingBackend drives deploy, status, endpoint_url, and teardown via sky_sdk.py."""
    fake_root = tmp_path / "fake-sky"
    fake_dir = Path(__file__).parent / "fake_sky"
    monkeypatch.setenv("FAKE_SKY_ROOT", str(fake_root))
    existing_pp = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv(
        "PYTHONPATH",
        f"{fake_dir}{os.pathsep}{existing_pp}" if existing_pp else str(fake_dir),
    )

    project = tmp_path / "project"
    project.mkdir()
    backend = SkyPilotServingBackend(
        {
            "state_dir": str(tmp_path / "state"),
            "copy": {"sources": {}},
            "sky_python": sys.executable,
        }
    )
    spec = ServingSpec(
        name="judge-svc",
        command=("python", "-m", "http.server", "8000"),
        port=8000,
    )
    handle = backend.deploy(spec, project=project)
    assert handle.backend == "skypilot"
    assert handle.service == "judge-svc"
    assert handle.url is not None
    assert handle.url.startswith("http://")
    assert "request_id" in handle.details
    assert "service_name" in handle.details

    assert backend.status(handle) is EndpointState.READY
    assert backend.endpoint_url(handle) == handle.url

    backend.teardown(handle)
    assert backend.status(handle) is EndpointState.TERMINATED
    assert backend.endpoint_url(handle) is None
