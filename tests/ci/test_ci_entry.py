"""``ci.yml`` is the one workflow a pull request runs, and ``required`` the one check main requires.

substrax runs its gates the way every stack repository does: ``ci.yml`` calls the shared
``python-gates.yml``, adds the checks only substrax has, and ends in a ``required`` job that fails
unless every other job succeeded or was skipped on purpose.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess  # nosec B404
import tomllib
from pathlib import Path
from typing import Any

import yaml
from packaging.specifiers import SpecifierSet
from packaging.version import Version


ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
ACTIONS = ROOT / ".github" / "actions"
GATES = "./.github/workflows/python-gates.yml"
GATE_SKIP = "${{ needs.already_tested.outputs.skip }}"
# examples.yml and codspeed.yml are no folded checks: the reusable workflows stack repositories call
# for their examples and for timing their benchmarks.
WORKFLOW_FILES = {
    "ci.yml",
    "codspeed.yml",
    "examples.yml",
    "macos.yml",
    "publish.yml",
    "python-gates.yml",
    "upstream-compat.yml",
}


def _load(name: str) -> dict[str, Any]:
    # BaseLoader keeps every scalar a string, so the `on:` key stays `on` rather than True.
    return yaml.load((WORKFLOWS / name).read_text(encoding="utf-8"), Loader=yaml.BaseLoader)  # noqa: S506


def _ci_jobs() -> dict[str, Any]:
    return _load("ci.yml")["jobs"]


def test_the_folded_workflows_are_gone() -> None:
    """Quality checks, security, docs and the build all run inside ``ci.yml`` through the gates."""
    assert {path.name for path in WORKFLOWS.glob("*.yml")} == WORKFLOW_FILES


def test_ci_runs_on_every_change_the_daily_audit_on_demand_and_for_a_release() -> None:
    """``workflow_call`` lets publish.yml run the whole of CI on the commit it releases."""
    on = _load("ci.yml")["on"]

    assert set(on) == {"push", "pull_request", "schedule", "workflow_dispatch", "workflow_call"}
    assert on["push"] == {"branches": ["main"]}
    assert on["pull_request"] == {"branches": ["main"]}


def test_the_scheduled_audit_runs_every_day() -> None:
    """A new advisory fails no code change: only a scheduled audit can meet it before a pull
    request does. A weekly schedule left up to seven days in which an unrelated pull request was
    the first run to see one (CVE-2026-53995 failed a pull request the day after the Monday audit
    passed on the same lock); a daily one leaves at most one."""
    schedule = _load("ci.yml")["on"]["schedule"]

    assert schedule == [{"cron": "0 0 * * *"}]


def test_a_scheduled_run_and_a_merge_never_cancel_each_other() -> None:
    concurrency = _load("ci.yml")["concurrency"]

    assert "github.event_name" in concurrency["group"]
    assert "github.ref" in concurrency["group"]
    assert concurrency["cancel-in-progress"] == "true"


def test_the_gates_are_called_with_the_merge_gate_and_the_audit_switch() -> None:
    gates = _ci_jobs()["gates"]

    assert gates["uses"] == GATES
    assert gates["with"]["package"] == "substrax"
    assert "flax.nnx" in gates["with"]["import-modules"].split()
    assert gates["with"]["already-tested"] == GATE_SKIP
    assert gates["with"]["only-security"] == "${{ github.event_name == 'schedule' }}"
    assert "if" not in gates, "the called jobs decide what stands down"


def test_the_derived_status_is_checked_by_the_gates_not_by_a_job_of_its_own() -> None:
    """The lint job of the shared gates runs the check for every repository that asks for it."""
    jobs = _ci_jobs()

    assert jobs["gates"]["with"]["derive-status"] == "true"
    assert "derive-status" not in jobs


def test_a_pull_request_runs_the_suite_in_four_shards_per_python() -> None:
    """Each leg took 6.5 to 11 minutes, nearly all of it pytest; four shards a leg, as datarax's
    (OWN-1109-SUBSTRAX-CI-SHARDS)."""
    gates = _ci_jobs()["gates"]

    assert json.loads(gates["with"]["test-shards"]) == [1, 2, 3, 4]


def test_the_partition_check_refuses_a_collection_far_smaller_than_the_suite() -> None:
    """The suite holds about 2,470 tests; a collection under 2,000 read the wrong thing."""
    gates = _ci_jobs()["gates"]

    assert int(gates["with"]["min-collected-tests"]) == 2000


def test_substraxs_own_checks_stand_down_on_a_proven_merge_and_on_the_schedule() -> None:
    for name, job in _ci_jobs().items():
        if name in {"already_tested", "gates", "required"}:
            continue
        assert "needs.already_tested.outputs.skip != 'true'" in job["if"], name
        assert "github.event_name != 'schedule'" in job["if"], name


def test_required_fails_unless_every_job_succeeded_or_was_skipped_on_purpose() -> None:
    jobs = _ci_jobs()
    required = jobs["required"]
    step = required["steps"][0]

    assert set(required["needs"]) == set(jobs) - {"required"}
    assert required["if"] == "always()"
    assert re.fullmatch(r"re-actors/alls-green@[0-9a-f]{40}", step["uses"])
    assert step["with"]["jobs"] == "${{ toJSON(needs) }}"


CONDITIONAL = re.compile(
    r"^\$\{\{ github\.event_name (?P<op>==|!=) '(?P<event>[a-z_]+)' "
    r"&& '(?P<then>[^']*)' \|\| '(?P<else>[^']*)' \}\}$"
)


def _evaluate(expression: str, event: str) -> str:
    """The value GitHub gives, on ``event``, the expression
    ``${{ github.event_name <op> '<e>' && '<a>' || '<b>' }}``.

    `&&` and `||` return an operand, and '' is falsy, so the expression yields `<a>` only when the
    comparison holds and `<a>` is non-empty: `cond && '' || 'list'` is `'list'` whatever `cond` is.
    """
    match = CONDITIONAL.match(expression)
    assert match, f"not a conditional this test can evaluate: {expression}"
    holds = (event == match["event"]) == (match["op"] == "==")
    return match["then"] if holds and match["then"] else match["else"]


def test_a_pull_request_may_skip_nothing() -> None:
    """Only a proven merge or the daily audit stands jobs down; a pull request allows no skip."""
    allowed = _ci_jobs()["required"]["steps"][0]["with"]["allowed-skips"]

    assert _evaluate(allowed, "pull_request") == ""
    for event in ("push", "schedule", "workflow_dispatch"):
        named = set(re.findall(r"[a-z_-]+", _evaluate(allowed, event)))
        assert named == set(_ci_jobs()) - {"already_tested", "required"}, event


def test_the_evaluator_reads_the_falsy_empty_string_as_github_does() -> None:
    """The pitfall the allowed-skips expression once had: an empty middle operand never wins."""
    pitfall = "${{ github.event_name == 'pull_request' && '' || 'gates' }}"

    assert _evaluate(pitfall, "pull_request") == "gates"
    assert _evaluate(pitfall, "push") == "gates"


def test_the_macos_night_calls_the_gates_on_macos_with_the_full_suite() -> None:
    gates = _load("macos.yml")["jobs"]["gates"]

    assert gates["uses"] == GATES
    assert gates["with"]["os"] == "macos-15"
    assert "only-security" not in gates["with"]
    shared = ("package", "pytest-args", "import-modules")
    assert {key: gates["with"][key] for key in shared} == {
        key: _ci_jobs()["gates"]["with"][key] for key in shared
    }


def _uses_everywhere() -> list[tuple[str, str]]:
    """Every ``uses:`` in substrax's workflows and local actions, a job's or a step's."""
    files = [*sorted(WORKFLOWS.glob("*.yml")), *sorted(ACTIONS.glob("*/action.yml"))]
    found: list[tuple[str, str]] = []
    for path in files:
        document = yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)  # noqa: S506
        jobs = document.get("jobs") or {}
        steps = [step for job in jobs.values() for step in job.get("steps", [])]
        steps += document.get("runs", {}).get("steps", [])
        uses = [str(job["uses"]) for job in jobs.values() if "uses" in job]
        uses += [str(step["uses"]) for step in steps if "uses" in step]
        found += [(path.relative_to(ROOT).as_posix(), use) for use in uses]
    return found


def test_every_action_in_every_workflow_is_pinned_by_commit() -> None:
    """A tag or branch can move under a release; a commit cannot.

    Local ``./`` uses are this tree.
    """
    uses = _uses_everywhere()
    unpinned = [
        f"{path}: {use}"
        for path, use in uses
        if not use.startswith("./") and not re.search(r"@[0-9a-f]{40}$", use)
    ]

    assert any(path.endswith("publish.yml") for path, _ in uses), "publish.yml was not read"
    assert unpinned == []


def test_every_job_in_ci_uses_the_uv_the_gates_pin() -> None:
    pinned = _load("python-gates.yml")["on"]["workflow_call"]["inputs"]["uv-version"]["default"]
    versions = [
        step["with"]["version"]
        for job in _ci_jobs().values()
        for step in job.get("steps", [])
        if str(step.get("uses", "")).startswith("astral-sh/setup-uv@")
    ]

    assert versions, "no setup-uv step in ci.yml; the contract is reading the wrong jobs"
    assert set(versions) == {pinned}


def test_the_gates_pin_the_audit_lock_action_main_holds() -> None:
    """The gates audit with the action main holds, so no caller audits with code main replaced.

    The pin is compared with origin/main, not with this tree: a pull request that changes the
    action can only pin a commit main already has, so it keeps the old pin and passes. Once it
    merges, this test fails every pull request until one moves the pin to that merge, the same
    order the stack's checker enforces for every consumer (`audit-lock-pin-is-stale`).
    """
    security = _load("python-gates.yml")["jobs"]["security"]["steps"]
    pin = next(
        str(step["uses"]) for step in security if "/audit-lock@" in str(step.get("uses", ""))
    ).split("@")[1]

    def tree(ref: str) -> str:
        return subprocess.run(  # noqa: S603  # nosec B603 - git with fixed arguments
            [shutil.which("git") or "git", "rev-parse", f"{ref}:.github/actions/audit-lock"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    assert tree(pin) == tree("origin/main")


def test_upstream_compat_is_scheduled_only_and_bypasses_cooldown() -> None:
    """The upstream canary never gates pull requests or pushes and bypasses exclude-newer."""
    doc = _load("upstream-compat.yml")
    assert set(doc["on"]) == {"schedule", "workflow_dispatch"}

    jobs = doc["jobs"]
    assert {"fresh-pypi-install", "latest-jax-stack"} <= set(jobs)
    fresh = jobs["fresh-pypi-install"]
    assert fresh["uses"] == GATES
    assert fresh["with"]["only-build"] == "true"
    assert "flax.nnx" in fresh["with"]["import-modules"]
    latest_runs = "\n".join(str(step.get("run", "")) for step in jobs["latest-jax-stack"]["steps"])
    assert "--exclude-newer false" in latest_runs
    checkout = jobs["latest-jax-stack"]["steps"][0]
    assert (checkout.get("with") or {}).get("fetch-depth") == "0"


def test_every_pinned_uv_version_satisfies_required_version() -> None:
    """Every literal uv pin across workflows satisfies ``[tool.uv] required-version``."""
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    required = SpecifierSet(pyproject["tool"]["uv"]["required-version"])

    checked = 0
    incompatible: list[str] = []
    for path in sorted(WORKFLOWS.glob("*.yml")):
        doc = _load(path.name)
        wc = (doc.get("on") or {}).get("workflow_call")
        inputs = (wc.get("inputs") or {}) if isinstance(wc, dict) else {}
        if "uv-version" in inputs:
            checked += 1
            ver = str(inputs["uv-version"]["default"])
            if Version(ver) not in required:
                incompatible.append(f"{path.name}:inputs.uv-version={ver}")
        for job_id, job in (doc.get("jobs") or {}).items():
            for step in job.get("steps", []):
                if not str(step.get("uses", "")).startswith("astral-sh/setup-uv@"):
                    continue
                ver = (step.get("with") or {}).get("version")
                if ver is not None and not str(ver).startswith("${{"):
                    checked += 1
                    if Version(str(ver)) not in required:
                        incompatible.append(f"{path.name}:{job_id}={ver}")

    assert checked >= 5, f"expected at least 5 literal uv pins, found {checked}"
    assert incompatible == [], incompatible
