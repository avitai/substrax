"""The bridge calls SkyPilot's public SDK and reads its native records, never its CLI's text."""

from enum import Enum
from pathlib import Path
from types import ModuleType

import pytest

from substrax.compute.sky_sdk import (
    cancel_job,
    cancel_request,
    down_cluster,
    launch_recorded,
    queue_snapshot,
    serve_down,
    serve_status_snapshot,
    serve_up_recorded,
)


class Status(Enum):
    """Provider record spelling."""

    RUNNING = "RUNNING"


def _sdk(**members: object) -> ModuleType:
    """A stand-in for the ``sky`` module holding exactly ``members``."""
    api = ModuleType("sky")
    vars(api).update(members)
    return api


def test_queue_uses_sdk_get_and_serializes_native_status() -> None:
    """SDK queue returns a request, whose result is a list of records."""
    calls: list[str] = []

    def queue(cluster: str) -> str:
        calls.append(cluster)
        return "request-id"

    def get(request: str) -> list[dict[str, object]]:
        assert request == "request-id"
        return [{"job_id": 4, "status": Status.RUNNING}]

    api = _sdk(queue=queue, get=get)
    assert queue_snapshot(api, "owned-cluster") == [{"job_id": "4", "status": "RUNNING"}]
    assert calls == ["owned-cluster"]


def test_queue_errors_are_not_reported_as_job_failure() -> None:
    """A transport error must remain visible to the caller."""

    def queue(cluster: str) -> str:
        raise ConnectionError(cluster)

    with pytest.raises(ConnectionError, match="owned-cluster"):
        queue_snapshot(_sdk(queue=queue, get=lambda request: request), "owned-cluster")


def test_launch_persists_request_before_waiting(tmp_path: Path) -> None:
    """A failed wait must leave the exact cancellable server request on disk."""
    receipt = tmp_path / "request.json"

    class Task:
        @staticmethod
        def from_yaml(path: str) -> str:
            return path

    def launch(task: str, **kwargs: object) -> str:
        assert task == "task.yaml"
        assert kwargs == {"cluster_name": "owned", "retry_until_up": False, "down": False}
        return "exact-request"

    def get(request: str) -> None:
        assert request == "exact-request"
        assert '"request_id": "exact-request"' in receipt.read_text()
        raise ConnectionError("client disconnected")

    api = _sdk(Task=Task, launch=launch, get=get)
    with pytest.raises(ConnectionError, match="disconnected"):
        launch_recorded(api, "task.yaml", "owned", receipt, down=False)
    assert receipt.exists()


def test_cancel_targets_only_the_recorded_request() -> None:
    """Cancelling a client process is insufficient to stop server provisioning."""
    calls: list[object] = []

    def api_cancel(**kwargs: object) -> str:
        calls.append(kwargs)
        return "cancel-operation"

    cancel_request(_sdk(api_cancel=api_cancel, get=calls.append), "owned-request")
    assert calls == [{"request_ids": ["owned-request"]}, "cancel-operation"]


def test_job_cleanup_uses_one_sdk_and_exact_job_id() -> None:
    """Cleanup uses public request APIs without switching to CLI display commands."""
    calls: list[object] = []

    def cancel(cluster: str, *, job_ids: list[int]) -> str:
        calls.append((cluster, job_ids))
        return "cancel-id"

    def down(cluster: str) -> str:
        calls.append(cluster)
        return "down-id"

    api = _sdk(cancel=cancel, down=down, get=calls.append)
    cancel_job(api, "owned", 7)
    down_cluster(api, "owned")
    assert calls == [("owned", [7]), "cancel-id", "owned", "down-id"]


def test_serve_up_persists_receipt_before_waiting_and_refuses_overwrite(tmp_path: Path) -> None:
    """serve_up_recorded writes the request receipt with open('x') before waiting on api.get."""
    receipt = tmp_path / "serve-request.json"

    class Task:
        @staticmethod
        def from_yaml(path: str) -> str:
            return path

    serve_mod = ModuleType("sky.serve")

    def up(task: str, *, service_name: str) -> str:
        assert task == "service.yaml"
        assert service_name == "sx-judge"
        return "serve-req-1"

    serve_mod.up = up  # type: ignore[attr-defined]

    def get_fail(request: str) -> None:
        assert request == "serve-req-1"
        assert '"request_id": "serve-req-1"' in receipt.read_text(encoding="utf-8")
        raise ConnectionError("lost connection during serve.up")

    api_fail = _sdk(Task=Task, serve=serve_mod, get=get_fail)
    with pytest.raises(ConnectionError, match=r"serve\.up"):
        serve_up_recorded(api_fail, "service.yaml", "sx-judge", receipt)
    assert receipt.exists()

    with pytest.raises(FileExistsError):
        serve_up_recorded(api_fail, "service.yaml", "sx-judge", receipt)


def test_serve_status_and_down_use_public_sdk() -> None:
    """serve_status_snapshot and serve_down delegate to sky.serve.{status,down} + sky.get."""
    calls: list[object] = []

    class ServiceStatus(Enum):
        READY = "READY"

    serve_mod = ModuleType("sky.serve")

    def status(*, service_names: list[str]) -> str:
        calls.append(("status", service_names))
        return "status-req"

    def down(service_name: str) -> str:
        calls.append(("down", service_name))
        return "down-req"

    serve_mod.status = status  # type: ignore[attr-defined]
    serve_mod.down = down  # type: ignore[attr-defined]

    def get(request: str) -> object:
        calls.append(("get", request))
        if request == "status-req":
            return [
                {
                    "name": "sx-judge",
                    "status": ServiceStatus.READY,
                    "endpoint": "http://127.0.0.1:30001",
                }
            ]
        return None

    api = _sdk(serve=serve_mod, get=get)
    assert serve_status_snapshot(api, "sx-judge") == [
        {"name": "sx-judge", "status": "READY", "endpoint": "http://127.0.0.1:30001"}
    ]
    serve_down(api, "sx-judge")
    assert calls == [
        ("status", ["sx-judge"]),
        ("get", "status-req"),
        ("down", "sx-judge"),
        ("get", "down-req"),
    ]
