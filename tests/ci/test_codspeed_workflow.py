"""``codspeed.yml``: a stack repository's benchmarks timed on one named machine, defined once.

A test asserts counts and reads no clock (``docs/api/testing.md``); speed is measured here, by
CodSpeed in walltime mode on its bare-metal runner, and compared with the base commit's
measurement on the same machine. A repository calls the workflow pinned by commit and grants it
``id-token: write`` for CodSpeed's OIDC upload.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "codspeed.yml"
GATES = ROOT / ".github" / "workflows" / "python-gates.yml"
RUNNER = "codspeed-macro-arm64-graviton-ubuntu-22-04"
PINNED = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+@[0-9a-f]{40}$")
SMOKE = "uv run --no-sync pytest $BENCHMARKS $PYTEST_ARGS"
MEASURE = "uv run --no-sync pytest ${{ inputs.benchmarks }} --codspeed ${{ inputs.pytest-args }}"
NO_CREDENTIALS = "env.HAS_CODSPEED_TOKEN != 'true' && env.CODSPEED_OIDC_ENABLED != 'true'"


def _load(path: Path) -> dict[str, Any]:
    # BaseLoader keeps every scalar a string, so the `on:` key stays `on` rather than True.
    return yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)  # noqa: S506


def _job() -> dict[str, Any]:
    (job,) = _load(WORKFLOW)["jobs"].values()
    return job


def _step(name: str) -> dict[str, Any]:
    (step,) = [step for step in _job()["steps"] if step.get("name") == name]
    return step


def test_it_runs_only_when_called_and_leaves_concurrency_to_the_caller() -> None:
    workflow = _load(WORKFLOW)

    assert set(workflow["on"]) == {"workflow_call"}
    assert "concurrency" not in workflow


def test_the_caller_names_its_benchmarks_and_may_pass_a_token() -> None:
    call = _load(WORKFLOW)["on"]["workflow_call"]

    assert call["inputs"]["benchmarks"]["required"] == "true"
    assert call["secrets"]["CODSPEED_TOKEN"]["required"] == "false"


def test_every_run_is_measured_on_the_same_named_machine_and_never_from_a_fork() -> None:
    """The runner is self-hosted, so a fork's pull request must not reach it."""
    job = _job()

    assert job["runs-on"] == RUNNER
    assert job["if"] == (
        "github.event_name != 'pull_request' || "
        "github.event.pull_request.head.repo.full_name == github.repository"
    )
    assert job["permissions"] == {"contents": "read", "id-token": "write"}


def test_every_action_is_pinned_by_commit() -> None:
    uses = [step["uses"] for step in _job()["steps"] if "uses" in step]

    assert len(uses) >= 4
    assert [action for action in uses if not PINNED.match(action)] == []


def test_it_installs_from_the_lock_with_the_uv_the_gates_use() -> None:
    gates_uv = _load(GATES)["on"]["workflow_call"]["inputs"]["uv-version"]["default"]
    inputs = _load(WORKFLOW)["on"]["workflow_call"]["inputs"]

    assert inputs["uv-version"]["default"] == gates_uv
    assert "uv sync --locked $SYNC_ARGS" in _step("Install the environment from the lock")["run"]


def test_the_machine_is_recorded_with_each_measurement() -> None:
    assert "lscpu" in _step("Record the machine")["run"]


def test_without_credentials_the_benchmarks_still_run_as_tests() -> None:
    smoke = _step("Run the benchmarks as tests")

    assert smoke["if"] == NO_CREDENTIALS
    assert smoke["run"].strip().endswith(SMOKE)
    assert _step("Explain the skipped CodSpeed upload")["if"] == NO_CREDENTIALS


def test_both_uploads_measure_the_same_command_in_walltime_mode() -> None:
    token = _step("Measure the benchmarks, uploading with the token")
    oidc = _step("Measure the benchmarks, uploading with OIDC")

    assert token["if"] == "env.HAS_CODSPEED_TOKEN == 'true'"
    assert oidc["if"] == "env.HAS_CODSPEED_TOKEN != 'true' && env.CODSPEED_OIDC_ENABLED == 'true'"
    assert token["with"] == {
        "mode": "walltime",
        "token": "${{ secrets.CODSPEED_TOKEN }}",
        "run": MEASURE,
    }
    assert oidc["with"] == {"mode": "walltime", "run": MEASURE}
    assert token["uses"] == oidc["uses"]


def test_an_empty_token_is_never_handed_to_the_runner() -> None:
    """A set-but-empty CODSPEED_TOKEN counts as a static token and the upload fails with 401."""
    env = _job()["env"]

    # A GitHub expression that is true or false, not a credential.
    assert env["HAS_CODSPEED_TOKEN"] == "${{ secrets.CODSPEED_TOKEN != '' }}"  # noqa: S105
    assert "CODSPEED_TOKEN" not in env
