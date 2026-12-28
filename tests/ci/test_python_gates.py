"""The shared ``python-gates`` workflow every stack repository calls, defined once.

It runs the Required gates of the engineering guide: the lock check, ruff, pyright, pre-commit,
pytest with the coverage floor and the changed-line floor, the dependency audit with Bandit, the
build with ``twine check``, a clean-install import, and the strict docs build. Repositories call it
at the job level, pinned by commit, so every rule here holds for every caller.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess  # nosec B404
import sys
import venv
from pathlib import Path
from typing import Any

import pytest
import yaml


WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "python-gates.yml"
INPUTS = {
    "package",
    "python-versions",
    "sync-args",
    "docs-sync-args",
    "pytest-args",
    "test-env",
    "apt-packages",
    "brew-packages",
    "import-modules",
    "os",
    "slim-os",
    "already-tested",
    "only-security",
    "only-build",
    "uv-version",
    "bandit-version",
    "coverage-version",
    "test-shards",
    "bandit-targets",
    "derive-status",
    "locked-wheel-deps",
    "min-collected-tests",
    "has-docs",
    "jax-cache",
}
SECRETS = {"git-token"}
JOBS = {"lint", "test", "shards", "coverage", "security", "build", "docs"}
# Two runners at a time on macOS, scarce for every repository; elsewhere 256, the most jobs a
# matrix may make, which is no cap.
MACOS_CAP = "${{ startsWith(inputs.os, 'macos') && 2 || 256 }}"
# The stack is a hierarchy built bottom-up from substrax: its shared workflow may use substrax's
# own actions and third-party actions, never another stack repository's.
STACK_OWNERS = ("avitai/", "mahdi-shafiei/")


def _workflow() -> dict[str, Any]:
    # BaseLoader keeps every scalar a string, so the `on:` key stays `on` rather than True.
    return yaml.load(WORKFLOW.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)  # noqa: S506


def _jobs() -> dict[str, Any]:
    return _workflow()["jobs"]


def _steps(job: str) -> list[dict[str, Any]]:
    return list(_jobs()[job]["steps"])


def _runs(job: str) -> str:
    return "\n".join(str(step.get("run", "")) for step in _steps(job))


def _env(step: dict[str, Any]) -> dict[str, str]:
    return {str(key): str(value) for key, value in (step.get("env") or {}).items()}


def _uses() -> list[str]:
    return [
        str(step["uses"])
        for job in _jobs().values()
        for step in job.get("steps", [])
        if "uses" in step
    ]


def test_it_runs_only_when_called_with_the_declared_inputs() -> None:
    workflow = _workflow()

    assert set(workflow["on"]) == {"workflow_call"}
    assert set(workflow["on"]["workflow_call"]["inputs"]) == INPUTS
    assert workflow["on"]["workflow_call"]["inputs"]["package"]["required"] == "true"
    assert set(workflow["on"]["workflow_call"]["secrets"]) == SECRETS
    assert workflow["on"]["workflow_call"]["secrets"]["git-token"]["required"] == "false"


def test_it_leaves_concurrency_and_env_to_the_caller() -> None:
    """A called workflow's `github.workflow` is the caller's.

    So a group here would cancel the caller.
    """
    workflow = _workflow()

    assert "concurrency" not in workflow
    assert "env" not in workflow
    assert [name for name, job in _jobs().items() if "concurrency" in job] == []


def test_it_runs_the_gate_jobs() -> None:
    assert set(_jobs()) == JOBS


def test_lint_runs_the_lock_check_pyright_and_every_hook() -> None:
    """pyright runs here itself: a repository's pre-commit file need not hold a pyright hook.

    ruff runs through the ruff and ruff-format hooks every stack repository's pre-commit file holds.
    A pathless `ruff format --check` would also format Python blocks inside Markdown, a gate no
    repository runs today.
    """
    runs = _runs("lint")

    for command in ("uv lock --check", "pyright --warnings", "pre-commit run --all-files"):
        assert command in runs, command


def test_lint_validates_the_pre_commit_configuration_before_running_its_hooks() -> None:
    """The engineering guide's Pre-commit gate is two commands, and the first is the config's own.

    The file is named: ``pre-commit validate-config`` with no file name validates nothing and
    exits 0 (pre-commit 4.6.2), in a directory whose configuration lacks a required key too.
    """
    runs = _runs("lint")

    assert "uv run --no-sync pre-commit validate-config .pre-commit-config.yaml" in runs
    assert runs.index("pre-commit validate-config") < runs.index("pre-commit run --all-files")


def test_lint_checks_the_derived_status_only_for_a_caller_that_asks() -> None:
    """Repositories that carry ``scripts/derive_status.py`` run its check in the lint job.

    The input is explicit and off by default: a step that ran "when the file exists" would pass
    silently in a repository that lost the file.
    """
    declared = _workflow()["on"]["workflow_call"]["inputs"]["derive-status"]
    step = next(step for step in _steps("lint") if "derive_status.py" in str(step.get("run", "")))

    assert declared["type"] == "boolean"
    assert declared["default"] == "false"
    assert step["if"] == (
        "${{ inputs.derive-status && (inputs.already-tested != 'true'"
        " || steps.precommit_probe.outputs.cache-hit != 'true') }}"
    )
    assert step["run"] == "uv run --no-sync python scripts/derive_status.py --check"


def test_pre_commit_leaves_the_suite_bandit_and_pyright_to_the_jobs_that_run_them() -> None:
    step = next(step for step in _steps("lint") if "pre-commit run" in str(step.get("run", "")))

    skipped = set(_env(step)["SKIP"].split(","))
    assert {"pytest", "bandit", "pyright"} <= skipped
    assert not {"ruff", "ruff-format"} & skipped


def test_lint_probes_the_pre_commit_cache_on_already_tested_merges() -> None:
    """Lint keeps warming the pre-commit cache main must hold, but skips the heavy sync and
    checks when an already-tested merge sees the pre-commit cache is already warm."""
    condition = _jobs()["lint"].get("if", "")
    steps = _steps("lint")
    probe = next(
        step
        for step in steps
        if str(step.get("uses", "")).startswith("actions/cache/restore@")
        and step.get("with", {}).get("lookup-only") == "true"
    )
    pyright = next(step for step in steps if "pyright --warnings" in str(step.get("run", "")))

    assert "already-tested" not in condition
    assert probe["if"] == "${{ inputs.already-tested == 'true' }}"
    assert probe["with"]["path"] == "~/.cache/pre-commit"
    assert "steps.precommit_probe.outputs.cache-hit != 'true'" in pyright["if"]


@pytest.mark.parametrize("job", ["test", "shards", "build", "docs"])
def test_parallel_gate_jobs_do_not_wait_on_lint(job: str) -> None:
    """Running test, shards, build, and docs alongside lint removes lint's wall-clock latency
    from every pull request without relaxing any required gate."""
    assert "needs" not in _jobs()[job]


def test_lint_restores_the_hook_environments_before_running_the_hooks() -> None:
    """Hook environments are built once per configuration, runner and Python, not every run.

    Without the cache every run installs every hook's environment again; the ``shellcheck-py``
    hook fetches the ShellCheck binary from GitHub releases, and an HTTP 504 there failed a run.
    """
    steps = _steps("lint")
    cache = next(
        index
        for index, step in enumerate(steps)
        if str(step.get("uses", "")).startswith("actions/cache@")
        and step["with"]["path"] == "~/.cache/pre-commit"
    )
    pre_commit = next(
        i for i, step in enumerate(steps) if "pre-commit run" in str(step.get("run", ""))
    )
    key = steps[cache]["with"]["key"]

    assert cache < pre_commit
    assert "hashFiles('.pre-commit-config.yaml')" in key
    assert "runner.os" in key
    assert "inputs.python-versions" in key


@pytest.mark.parametrize("job", ["test", "shards", "coverage", "security", "build", "docs"])
def test_work_a_pull_request_already_proved_stands_down(job: str) -> None:
    assert "inputs.already-tested != 'true'" in _jobs()[job]["if"]


@pytest.mark.parametrize("job", ["lint", "test", "shards", "coverage", "build", "docs"])
def test_the_scheduled_audit_runs_security_alone(job: str) -> None:
    assert "!inputs.only-security" in _jobs()[job]["if"]
    assert "only-security" not in _jobs()["security"].get("if", "")


@pytest.mark.parametrize(("job", "cap"), [("test", MACOS_CAP), ("build", "2")])
def test_the_matrix_jobs_run_on_the_callers_runner_under_the_macos_cap(job: str, cap: str) -> None:
    """The build has two legs; the tests' shards run all at once except on macOS."""
    spec = _jobs()[job]

    assert spec["runs-on"] == "${{ inputs.os }}"
    assert spec["strategy"]["max-parallel"] == cap
    assert spec["strategy"]["fail-fast"] == "false"
    assert spec["strategy"]["matrix"]["python-version"] == "${{ fromJSON(inputs.python-versions) }}"


def _pytest_step() -> dict[str, Any]:
    return next(step for step in _steps("test") if "pytest" in str(step.get("run", "")))


def test_the_tests_run_in_the_callers_shards() -> None:
    """One job per Python and shard; a caller that names no shards runs the suite whole."""
    spec = _jobs()["test"]
    inputs = _workflow()["on"]["workflow_call"]["inputs"]

    assert json.loads(inputs["test-shards"]["default"]) == [1]
    assert spec["strategy"]["matrix"]["group"] == "${{ fromJSON(inputs.test-shards) }}"
    assert "${{ matrix.group }}" in spec["name"]
    assert (
        _env(_pytest_step()).items()
        >= {
            "SHARDS": "${{ inputs.test-shards }}",
            "GROUP": "${{ matrix.group }}",
            "SEED": "${{ github.run_id }}",
        }.items()
    )


def _pytest_arguments(
    tmp_path: Path,
    *,
    shards: str,
    group: str,
    pytest_args: str = "tests/ -p randomly -v",
) -> list[str]:
    """The arguments the test step gives pytest, its ``uv`` stubbed to print them one a line.

    The stub writes ``.coverage`` as pytest-cov does, for the step to hand on.
    """
    shim = tmp_path / "shim"
    shim.mkdir(parents=True)
    (shim / "uv").write_text(
        "#!/usr/bin/env bash\nprintf '%s\\n' \"$@\"\n: > .coverage\n", encoding="utf-8"
    )
    (shim / "uv").chmod(0o755)
    env = {
        "PATH": os.pathsep.join([str(shim), os.environ.get("PATH", "")]),
        "PYTEST_ARGS": pytest_args,
        "SHARDS": shards,
        "GROUP": group,
        "SEED": "4242",
    }
    bash = [shutil.which("bash") or "bash", "--noprofile", "--norc", "-eo", "pipefail", "-c"]
    result = subprocess.run(  # noqa: S603  # nosec B603 - bash running the workflow's own step
        [*bash, str(_pytest_step()["run"])],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.splitlines()


def test_a_shard_runs_its_group_of_one_collection_ordered_by_the_runs_seed(tmp_path: Path) -> None:
    """pytest-randomly orders the collection before pytest-split assigns it, so every shard of a run
    takes the run's id as its seed: one order, each test in exactly one shard. Separate seeds
    duplicated 110 tests and dropped 119 in datarax (OWN-1001-SPEED)."""
    arguments = _pytest_arguments(tmp_path, shards="[1, 2, 3, 4]", group="3")

    assert arguments[:3] == ["run", "--no-sync", "pytest"]
    assert arguments[3:7] == ["tests/", "-p", "randomly", "-v"]
    assert " ".join(arguments[7:]).split(" --cov")[0] == (
        "--splits 4 --group 3 --splitting-algorithm least_duration --randomly-seed=4242"
    )


def test_an_unsharded_run_passes_no_split_or_seed(tmp_path: Path) -> None:
    """A caller with one shard needs neither pytest-split nor pytest-randomly installed."""
    arguments = _pytest_arguments(tmp_path, shards="[1]", group="1")

    assert not [argument for argument in arguments if argument.startswith(("--splits", "--group"))]
    assert not [argument for argument in arguments if argument.startswith("--randomly-seed")]


@pytest.mark.parametrize(
    ("pytest_args", "expected_args"),
    [
        (
            '-n auto -q -m "not integration"',
            ["-n", "auto", "-q", "-m", "not integration"],
        ),
        (
            "-n auto -q -m not(integration)",
            ["-n", "auto", "-q", "-m", "not(integration)"],
        ),
        ("", []),
    ],
)
def test_pytest_args_preserve_quoted_expressions_and_empty_values_in_test_job(
    tmp_path: Path, pytest_args: str, expected_args: list[str]
) -> None:
    """Quoted multi-word marker expressions reach pytest intact without shell splitting."""
    arguments = _pytest_arguments(tmp_path, shards="[1]", group="1", pytest_args=pytest_args)

    assert arguments == [
        "run",
        "--no-sync",
        "pytest",
        *expected_args,
        "--cov-fail-under=0",
        "--cov-report=xml",
    ]


def test_pytest_args_pass_shell_metacharacters_and_globs_literally_in_test_job(
    tmp_path: Path,
) -> None:
    """Shell command substitutions, separators, and globs are never evaluated or expanded."""
    (tmp_path / "sentinel.txt").write_text("do not expand", encoding="utf-8")
    arguments = _pytest_arguments(
        tmp_path,
        shards="[1]",
        group="1",
        pytest_args="$(whoami); id *.txt",
    )

    assert arguments == [
        "run",
        "--no-sync",
        "pytest",
        "$(whoami);",
        "id",
        "*.txt",
        "--cov-fail-under=0",
        "--cov-report=xml",
    ]


def _packages_step(manager: str) -> dict[str, Any]:
    step = next(
        (step for step in _steps("test") if f"{manager} install" in str(step.get("run", ""))),
        None,
    )
    assert step is not None, f"the test job has no step that runs {manager} install"
    return step


@pytest.mark.parametrize(
    ("manager", "name", "system", "variable"),
    [
        ("apt-get", "apt-packages", "Linux", "APT_PACKAGES"),
        ("brew", "brew-packages", "macOS", "BREW_PACKAGES"),
    ],
)
def test_the_test_job_installs_the_system_packages_a_caller_names(
    manager: str, name: str, system: str, variable: str
) -> None:
    """A suite may drive a system tool the runner image lacks: macOS ships bash 3.2, and a caller
    whose tests run scripts that need bash 4.3 had to skip them in this job (utilifex).

    Each list is for one package manager, since a package's name differs between them; the step
    for a manager runs only on its system and only when the caller named something, before the
    tests. The list reaches the script through ``env``.
    """
    declared = _workflow()["on"]["workflow_call"]["inputs"][name]
    steps = _steps("test")
    step = _packages_step(manager)

    assert declared["type"] == "string"
    assert declared["default"] == ""
    assert step["if"] == f"${{{{ inputs.{name} != '' && runner.os == '{system}' }}}}"
    assert _env(step) == {variable: f"${{{{ inputs.{name} }}}}"}
    assert steps.index(step) < steps.index(_pytest_step())


def _install_packages(
    tmp_path: Path, manager: str, variable: str, packages: str
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    """The package step's own script, with ``sudo``, ``apt-get`` and ``brew`` replaced by recorders.

    Returns the result and the recorded command lines, one string per call.
    """
    shim = tmp_path / "shim"
    shim.mkdir(parents=True)
    record = tmp_path / "calls"
    for tool in ("apt-get", "brew"):
        (shim / tool).write_text(
            f'#!/usr/bin/env bash\nprintf \'%s\\n\' "{tool} $*" >> "$RECORD"\n',
            encoding="utf-8",
        )
        (shim / tool).chmod(0o755)
    (shim / "sudo").write_text('#!/usr/bin/env bash\nexec "$@"\n', encoding="utf-8")
    (shim / "sudo").chmod(0o755)
    bash = [shutil.which("bash") or "bash", "--noprofile", "--norc", "-eo", "pipefail", "-c"]
    result = subprocess.run(  # noqa: S603  # nosec B603 - bash running the workflow's own step
        [*bash, str(_packages_step(manager)["run"])],
        cwd=tmp_path,
        env={
            "PATH": os.pathsep.join([str(shim), os.environ.get("PATH", "")]),
            variable: packages,
            "RECORD": str(record),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    calls = record.read_text(encoding="utf-8").splitlines() if record.exists() else []
    return result, calls


def test_the_apt_step_installs_each_named_package_after_an_update(tmp_path: Path) -> None:
    result, calls = _install_packages(tmp_path, "apt-get", "APT_PACKAGES", "restic  jq")

    assert result.returncode == 0, result.stderr
    assert calls == [
        "apt-get update",
        "apt-get install -y --no-install-recommends restic jq",
    ]


def test_the_brew_step_installs_each_named_package(tmp_path: Path) -> None:
    result, calls = _install_packages(tmp_path, "brew", "BREW_PACKAGES", "bash jq")

    assert result.returncode == 0, result.stderr
    assert calls == ["brew install bash jq"]


@pytest.mark.parametrize(
    ("manager", "variable"), [("apt-get", "APT_PACKAGES"), ("brew", "BREW_PACKAGES")]
)
@pytest.mark.parametrize(
    "packages", ["bash --force", "-y", "jq;id", "jq $(id)", "bash\n--cask evil", "a/b"]
)
def test_a_package_step_refuses_a_word_that_is_not_a_package_name(
    tmp_path: Path, manager: str, variable: str, packages: str
) -> None:
    """A list holds package names and nothing else: a word that begins with ``-`` would be an
    option to the package manager, run with ``sudo`` on Linux, and the workflow is called by
    other repositories. Nothing is installed when any word is refused."""
    result, calls = _install_packages(tmp_path, manager, variable, packages)

    assert result.returncode != 0
    assert "not a package name" in result.stderr
    assert calls == []


def _partition_step() -> dict[str, Any]:
    return next(step for step in _steps("shards") if "--collect-only" in str(step.get("run", "")))


def test_a_sharded_run_checks_its_shards_against_the_whole_collection() -> None:
    """Every shard green proves nothing about the split: in receptifex four shards each passed
    while their union held 616 of 949 tests (its ci.yml records run 42931184561). The check takes
    the run's seed and the caller's pytest arguments, as the test job does, and a caller that
    runs the suite whole has no partition to check."""
    spec = _jobs()["shards"]
    floor = _workflow()["on"]["workflow_call"]["inputs"]["min-collected-tests"]

    assert "needs" not in spec
    assert spec["runs-on"] == "ubuntu-latest"
    assert "fromJSON(inputs.test-shards)[1] != null" in spec["if"]
    assert floor["default"] == "1"
    assert (
        _env(_partition_step()).items()
        >= {
            "PYTEST_ARGS": "${{ inputs.pytest-args }}",
            "SHARDS": "${{ inputs.test-shards }}",
            "SEED": "${{ github.run_id }}",
            "FLOOR": "${{ inputs.min-collected-tests }}",
        }.items()
    )


_COLLECTION = [f"tests/test_demo.py::test_{index}" for index in range(8)]


def _partition(
    tmp_path: Path,
    groups: dict[str, list[str]],
    *,
    floor: str = "1",
    padded_wc: bool = False,
    pytest_args: str = "tests/ -p randomly -v",
) -> subprocess.CompletedProcess[str]:
    """The partition step, its ``uv`` stubbed to collect ``groups`` and to record its arguments.

    The stub prints a group's ids when ``--group`` is among its arguments and the whole collection
    otherwise, each beside a line that is no test id, as pytest prints a summary. ``padded_wc``
    puts a ``wc`` first on ``PATH`` that right-aligns its count in eight columns, as BSD's does.
    """
    shim = tmp_path / "shim"
    shim.mkdir(parents=True)
    listing = tmp_path / "listing"
    listing.mkdir()
    (listing / "all").write_text("\n".join(_COLLECTION) + "\n", encoding="utf-8")
    for group, ids in groups.items():
        (listing / group).write_text("".join(f"{each}\n" for each in ids), encoding="utf-8")
    (shim / "uv").write_text(
        "#!/usr/bin/env bash\n"
        'printf \'%s\\n\' "$*" >> "$LISTING/calls"\n'
        f'"{sys.executable}" -c \'import json, sys; print(json.dumps(sys.argv[1:]))\' "$@" '
        '>> "$LISTING/argv.jsonl"\n'
        "group=all\n"
        'while [ $# -gt 0 ]; do [ "$1" = --group ] && group=$2; shift; done\n'
        'cat "$LISTING/$group"\n'
        "echo '8 tests collected in 0.01s'\n",
        encoding="utf-8",
    )
    (shim / "uv").chmod(0o755)
    if padded_wc:
        real_wc = shutil.which("wc")
        assert real_wc is not None, "the step counts lines with wc"
        (shim / "wc").write_text(
            f'#!/usr/bin/env bash\nprintf "%8d\\n" "$({real_wc} "$@")"\n', encoding="utf-8"
        )
        (shim / "wc").chmod(0o755)
    env = {
        "PATH": os.pathsep.join([str(shim), os.environ.get("PATH", "")]),
        "PYTEST_ARGS": pytest_args,
        "SHARDS": json.dumps([int(group) for group in groups]),
        "SEED": "4242",
        "FLOOR": floor,
        "LISTING": str(listing),
        "RUNNER_TEMP": str(tmp_path),
    }
    bash = [shutil.which("bash") or "bash", "--noprofile", "--norc", "-eo", "pipefail", "-c"]
    return subprocess.run(  # noqa: S603  # nosec B603 - bash running the workflow's own step
        [*bash, str(_partition_step()["run"])],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_shards_that_partition_the_collection_pass(tmp_path: Path) -> None:
    result = _partition(tmp_path, {"1": _COLLECTION[:3], "2": _COLLECTION[3:]})

    assert result.returncode == 0, result.stdout + result.stderr
    assert "8 tests; 8 across the shards; 0 in two shards, 0 in none" in result.stdout


def test_the_counts_read_the_same_where_wc_pads_its_output(tmp_path: Path) -> None:
    """BSD's ``wc`` right-aligns its count, so the step's messages must not depend on GNU's bare
    number: the suite that runs this step's script also runs on macOS."""
    split = {"1": _COLLECTION[:3], "2": _COLLECTION[3:]}
    passing = _partition(tmp_path / "a", split, padded_wc=True)
    short = _partition(tmp_path / "b", {"1": _COLLECTION}, floor="9", padded_wc=True)

    assert passing.returncode == 0, passing.stdout + passing.stderr
    assert "8 tests; 8 across the shards; 0 in two shards, 0 in none" in passing.stdout
    assert short.returncode == 1
    assert "collected 8 test ids, fewer than the floor of 9" in short.stdout


def test_the_shards_collect_as_the_test_job_does_with_ids_one_a_line(tmp_path: Path) -> None:
    """``--verbosity=-1`` follows the caller's arguments, so a caller's ``-v`` cannot turn the id
    list back into a tree; each group takes the split and the seed its test job takes."""
    _partition(tmp_path, {"1": _COLLECTION[:3], "2": _COLLECTION[3:]})

    calls = (tmp_path / "listing" / "calls").read_text(encoding="utf-8").splitlines()
    collect = "run --no-sync pytest tests/ -p randomly -v --collect-only --verbosity=-1 --no-cov"
    assert calls == [
        f"{collect} --randomly-seed=4242",
        f"{collect} --randomly-seed=4242 --splits 2 --group 1 --splitting-algorithm least_duration",
        f"{collect} --randomly-seed=4242 --splits 2 --group 2 --splitting-algorithm least_duration",
    ]


@pytest.mark.parametrize(
    ("pytest_args", "expected_args"),
    [
        (
            '-n auto -q -m "not integration"',
            ["-n", "auto", "-q", "-m", "not integration"],
        ),
        (
            "-n auto -q -m not(integration)",
            ["-n", "auto", "-q", "-m", "not(integration)"],
        ),
        ("", []),
        ("$(whoami); id", ["$(whoami);", "id"]),
    ],
)
def test_shards_collect_preserves_pytest_args_token_boundaries(
    tmp_path: Path, pytest_args: str, expected_args: list[str]
) -> None:
    """The shards check parses ``PYTEST_ARGS`` with the same token boundaries as ``test``."""
    result = _partition(
        tmp_path,
        {"1": _COLLECTION[:3], "2": _COLLECTION[3:]},
        pytest_args=pytest_args,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    recorded = [
        json.loads(line)
        for line in (tmp_path / "listing" / "argv.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    base = [
        "run",
        "--no-sync",
        "pytest",
        *expected_args,
        "--collect-only",
        "--verbosity=-1",
        "--no-cov",
        "--randomly-seed=4242",
    ]
    assert recorded == [
        base,
        [*base, "--splits", "2", "--group", "1", "--splitting-algorithm", "least_duration"],
        [*base, "--splits", "2", "--group", "2", "--splitting-algorithm", "least_duration"],
    ]


def test_a_test_in_two_shards_fails_the_check(tmp_path: Path) -> None:
    result = _partition(tmp_path, {"1": _COLLECTION[:4], "2": _COLLECTION[3:]})

    assert result.returncode != 0
    assert "1 in two shards, 0 in none, 0 not in the collection" in result.stdout


def test_a_test_in_no_shard_fails_the_check(tmp_path: Path) -> None:
    result = _partition(tmp_path, {"1": _COLLECTION[:3], "2": _COLLECTION[4:]})

    assert result.returncode != 0
    assert "0 in two shards, 1 in none, 0 not in the collection" in result.stdout


def test_a_shard_holding_a_test_the_collection_lacks_fails_the_check(tmp_path: Path) -> None:
    stray = "tests/test_demo.py::test_stray"
    result = _partition(tmp_path, {"1": [*_COLLECTION[:3], stray], "2": _COLLECTION[3:]})

    assert result.returncode != 0
    assert "0 in two shards, 0 in none, 1 not in the collection" in result.stdout


def test_a_collection_below_the_callers_floor_fails_before_any_comparison(tmp_path: Path) -> None:
    """An id extraction that matches nothing compares empty sets, which agree: the floor is the
    liveness check, and a caller sets it from the size of its own suite."""
    result = _partition(tmp_path, {"1": _COLLECTION[:3], "2": _COLLECTION[3:]}, floor="9")

    assert result.returncode != 0
    assert "collected 8 test ids, fewer than the floor of 9" in result.stdout + result.stderr


def test_each_shard_reports_its_coverage_for_the_coverage_job_to_hold(tmp_path: Path) -> None:
    """A multi-shard run hands each shard's data to the coverage job; a single-shard run holds
    the coverage floor inline without spinning up an extra runner."""
    arguments = _pytest_arguments(tmp_path, shards="[1, 2]", group="1")
    upload = next(
        step
        for step in _steps("test")
        if str(step.get("uses", "")).startswith("actions/upload-artifact@")
    )

    assert "--cov-fail-under=0" in arguments
    assert "--cov-report=xml" in arguments
    assert (tmp_path / ".coverage.shard-1").is_file()
    assert not (tmp_path / ".coverage").exists()
    assert upload["if"] == "${{ fromJSON(inputs.test-shards)[1] != null }}"
    assert upload["with"]["name"] == "coverage-${{ matrix.python-version }}-${{ matrix.group }}"
    assert upload["with"]["path"] == ".coverage.shard-${{ matrix.group }}"
    assert upload["with"]["include-hidden-files"] == "true"
    assert upload["with"]["if-no-files-found"] == "error"

    single_inline = next(
        step for step in _steps("test") if step.get("name") == "Coverage over the unsharded suite"
    )
    single_diff = next(
        step
        for step in _steps("test")
        if step.get("name") == "Coverage on changed lines (unsharded, at least 80%)"
    )
    assert single_inline["if"] == "${{ fromJSON(inputs.test-shards)[1] == null }}"
    assert "coverage report" in single_inline["run"]
    assert "--fail-under" not in single_inline["run"]
    assert "fromJSON(inputs.test-shards)[1] == null" in single_diff["if"]
    assert (
        "diff-cover coverage.xml --compare-branch=origin/main --fail-under=80" in single_diff["run"]
    )


def test_the_coverage_job_holds_each_pythons_shards_together_to_the_floors() -> None:
    """Each Python's shards are combined and reported against the configured floor on the slim
    runner without installing the full project environment, and the lines a pull request changes
    are held to 80% on the first Python."""
    spec = _jobs()["coverage"]
    download = next(
        step
        for step in _steps("coverage")
        if str(step.get("uses", "")).startswith("actions/download-artifact@")
    )
    runs = _runs("coverage")
    diff = next(step for step in _steps("coverage") if "diff-cover" in str(step.get("run", "")))
    checkout = next(
        step
        for step in _steps("coverage")
        if str(step.get("uses", "")).startswith("actions/checkout@")
    )

    assert spec["needs"] == "test"
    assert spec["runs-on"] == "${{ inputs.slim-os }}"
    assert "fromJSON(inputs.test-shards)[1] != null" in spec["if"]
    assert "uv sync" not in runs
    assert spec["strategy"]["matrix"]["python-version"] == "${{ fromJSON(inputs.python-versions) }}"
    assert download["with"]["pattern"] == "coverage-${{ matrix.python-version }}-*"
    assert download["with"]["path"] == "shards"
    assert download["with"]["merge-multiple"] == "true"
    for command in ("coverage combine shards", "coverage report", "coverage xml"):
        assert command in runs, command
    assert "--fail-under" not in runs.split("diff-cover")[0], "the floor is the configured one"
    assert "--fail-under=80" in diff["run"]
    assert "--compare-branch=origin/main" in diff["run"]
    assert "github.event_name == 'pull_request'" in diff["if"]
    assert FIRST_PYTHON.removeprefix("${{ ").removesuffix(" }}") in diff["if"]
    assert checkout["with"]["fetch-depth"] == "0"


_MEASURED = "def one():\n    return 1\n\n\ndef two():\n    return 2\n"


@pytest.mark.parametrize("shards", [1, 2])
def test_the_coverage_job_combines_one_shard_or_many(tmp_path: Path, shards: int) -> None:
    """The coverage step's own script, run where download-artifact leaves the shards' data.

    download-artifact writes one artifact into its path and several into a directory each
    (``src/download-artifact.ts:190-194``, v8.0.2), unless ``merge-multiple`` lays every file side
    by side, so each shard's data has a name of its own and one shard reads as many do.
    """
    step = next(s for s in _steps("coverage") if s.get("name") == "Coverage over every shard")
    (tmp_path / "measured.py").write_text(_MEASURED, encoding="utf-8")
    (tmp_path / "shards").mkdir()
    for group in range(1, shards + 1):
        driver = tmp_path / f"drive_{group}.py"
        driver.write_text(f"import measured\n\nmeasured.{('one', 'two')[group - 1]}()\n")
        subprocess.run(  # noqa: S603  # nosec B603 - this interpreter with fixed arguments
            [
                sys.executable,
                "-m",
                "coverage",
                "run",
                "--source",
                ".",
                "--data-file",
                str(tmp_path / "shards" / f".coverage.shard-{group}"),
                str(driver),
            ],
            cwd=tmp_path,
            check=True,
        )
    shim = tmp_path / "bin" / "uvx"
    shim.parent.mkdir()
    shim.write_text(
        '#!/bin/sh\n[ "$1" = "--from" ] && [ "$3" = "coverage" ] || exit 97\nshift 3\n'
        f'exec "{sys.executable}" -m coverage "$@"\n',
        encoding="utf-8",
    )
    shim.chmod(0o755)

    done = subprocess.run(  # noqa: S603  # nosec B603 - bash with the workflow's own script
        [shutil.which("bash") or "bash", "-e", "-c", str(step["run"])],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": f"{shim.parent}{os.pathsep}{os.environ['PATH']}",
            "COVERAGE_VERSION": "7.16.0",
        },
        capture_output=True,
        text=True,
        check=False,
    )

    assert done.returncode == 0, done.stderr
    assert (tmp_path / "coverage.xml").is_file()
    report = (tmp_path / "coverage.xml").read_text(encoding="utf-8")
    # One shard calls one() only, so two()'s body is the one line left unrun; two shards run both.
    assert report.count('hits="0"') == (1 if shards == 1 else 0)


def test_security_audits_the_lock_after_setup_uv_through_substrax_by_commit() -> None:
    """A called workflow resolves `./` in the caller's checkout, so the action is named in full."""
    uses = [str(step.get("uses", "")) for step in _steps("security")]

    audit = next(index for index, use in enumerate(uses) if "/.github/actions/audit-lock@" in use)
    assert re.fullmatch(r"avitai/substrax/\.github/actions/audit-lock@[0-9a-f]{40}", uses[audit])
    assert any(use.startswith("astral-sh/setup-uv@") for use in uses[:audit])


def test_bandit_runs_whatever_the_audit_found_and_its_failure_fails_the_job() -> None:
    bandit = next(step for step in _steps("security") if "bandit " in str(step.get("run", "")))

    assert bandit.get("if") == "${{ !cancelled() }}"
    assert "continue-on-error" not in bandit
    assert "||" not in bandit["run"]
    assert _env(bandit)["PACKAGE"] == "${{ inputs.package }}"
    assert _env(bandit)["BANDIT_TARGETS"] == "${{ inputs.bandit-targets }}"


def _bandit_command(tmp_path: Path, targets: str) -> list[str]:
    """The arguments the Bandit step passes, run with ``uvx`` replaced by a recorder."""
    bandit = next(step for step in _steps("security") if "bandit " in str(step.get("run", "")))
    recorder = tmp_path / "uvx"
    recorder.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "$RECORD"\n', encoding="utf-8")
    recorder.chmod(0o755)
    record = tmp_path / "record"
    environment = {
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "PACKAGE": "demo",
        "BANDIT_TARGETS": targets,
        "BANDIT_VERSION": "1.9.4",
        "RECORD": str(record),
    }
    bash = shutil.which("bash")
    assert bash is not None
    subprocess.run([bash, "-euo", "pipefail", "-c", bandit["run"]], env=environment, check=True)  # nosec B603  # noqa: S603
    return record.read_text(encoding="utf-8").split()


def test_bandit_scans_the_package_unless_the_caller_names_its_targets(tmp_path: Path) -> None:
    """A repository whose code Bandit must read lies outside ``src/<package>`` names every target.

    calibrax scans its examples, and a flat-layout repository has no ``src``. The default stays
    the package, so a caller that passes nothing runs the guide's command unchanged, via isolated
    ``uvx`` on the slim runner without syncing the project environment.
    """
    assert _jobs()["security"]["runs-on"] == "${{ inputs.slim-os }}"
    assert "uv sync" not in _runs("security")
    default = _bandit_command(tmp_path, "")
    named = _bandit_command(tmp_path, "src/demo examples")

    assert default == [
        "--from",
        "bandit==1.9.4",
        "bandit",
        "-r",
        "src/demo",
        "-c",
        "pyproject.toml",
        "-ll",
    ]
    assert named == [
        "--from",
        "bandit==1.9.4",
        "bandit",
        "-r",
        "src/demo",
        "examples",
        "-c",
        "pyproject.toml",
        "-ll",
    ]


def test_bandit_runs_once_as_the_engineering_guides_gate() -> None:
    """The guide's gate is one command, ``bandit -r src/ -ll``, and the job runs only that.

    A second run that only wrote a JSON report stated the threshold again and left it at Bandit's
    default, Low: findings the gate passes failed the step after it. Nothing read the report.
    """
    runs = [line.strip() for line in _runs("security").splitlines() if "bandit " in line]
    uploads = [
        step["with"]["path"]
        for step in _steps("security")
        if str(step.get("uses", "")).startswith("actions/upload-artifact@")
    ]

    assert len(runs) == 1, runs
    assert re.search(r"\sbandit -r \$targets -c pyproject\.toml -ll(\s|$)", runs[0])
    assert uploads == []


def _import_check() -> dict[str, Any]:
    check = next(
        (step for step in _steps("build") if "importlib.metadata" in str(step.get("run", ""))),
        None,
    )
    assert check is not None, "the build job has no step that checks the installed version"
    return check


def test_the_build_is_checked_and_installed_in_a_clean_environment_before_the_import() -> None:
    steps = _steps("build")
    runs = _runs("build")
    install = next(
        i for i, step in enumerate(steps) if "uv pip install" in str(step.get("run", ""))
    )

    assert "uv build" in runs
    assert "twine check --strict" in runs
    assert install < steps.index(_import_check())
    assert _env(_import_check()) == {
        "PACKAGE": "${{ inputs.package }}",
        "MODULES": "${{ inputs.import-modules }}",
    }


def test_the_first_python_leg_uploads_the_distributions_a_release_publishes() -> None:
    """A repository's ``publish.yml`` releases the distributions CI built and checked, by this name.

    One leg uploads, since an artifact name is unique within a run, and only after the import check,
    so a release never carries distributions that failed it.
    """
    steps = _steps("build")
    upload = next(
        (
            step
            for step in steps
            if str(step.get("uses", "")).startswith("actions/upload-artifact@")
        ),
        None,
    )

    assert upload is not None, "the build job uploads no distributions"
    assert steps.index(_import_check()) < steps.index(upload)
    assert upload["if"] == "${{ matrix.python-version == fromJSON(inputs.python-versions)[0] }}"
    assert upload["with"]["name"] == "python-package-distributions"
    assert upload["with"]["path"] == "dist/"
    assert upload["with"]["if-no-files-found"] == "error"


def _run_import_check(
    tmp_path: Path,
    *,
    declared: str | None,
    installed: str = "1.0",
    modules: str = "",
    source_version: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run the build job's import check, as the runner does, against a fake installed wheel.

    ``fakepkg`` declares ``declared`` as ``__version__`` (none when None) and is installed as the
    distribution ``fake-dist`` at ``installed``, the name the project's ``pyproject.toml`` gives.
    ``source_version`` puts a ``fakepkg`` source tree with that version in the project directory,
    where a flat-layout repository keeps its package.
    """
    runner = tmp_path / "runner"
    clean = runner / "clean"
    venv.EnvBuilder(with_pip=False, symlinks=True).create(clean)
    purelib = Path(
        subprocess.run(  # noqa: S603  # nosec B603 - the venv's python with fixed arguments
            [
                clean / "bin" / "python",
                "-c",
                "import sysconfig; print(sysconfig.get_path('purelib'))",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )
    (purelib / "fakepkg").mkdir()
    (purelib / "fakepkg" / "__init__.py").write_text(
        "" if declared is None else f'__version__ = "{declared}"\n', encoding="utf-8"
    )
    metadata = purelib / f"fake_dist-{installed}.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: fake-dist\nVersion: {installed}\n", encoding="utf-8"
    )

    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text('[project]\nname = "fake-dist"\n', encoding="utf-8")
    if source_version is not None:
        (project / "fakepkg").mkdir()
        (project / "fakepkg" / "__init__.py").write_text(
            f'__version__ = "{source_version}"\n', encoding="utf-8"
        )

    # The runner's default shell for a `run:` step.
    bash = [shutil.which("bash") or "bash", "--noprofile", "--norc", "-eo", "pipefail", "-c"]
    return subprocess.run(  # noqa: S603  # nosec B603 - bash running the workflow's own step
        [*bash, str(_import_check()["run"])],
        cwd=project,
        env={**os.environ, "RUNNER_TEMP": str(runner), "PACKAGE": "fakepkg", "MODULES": modules},
        capture_output=True,
        text=True,
        check=False,
    )


def test_the_import_check_passes_a_version_that_matches_the_installed_metadata(
    tmp_path: Path,
) -> None:
    result = _run_import_check(tmp_path, declared="1.0")

    assert result.returncode == 0, result.stderr


def test_the_import_check_fails_a_version_the_installed_metadata_contradicts(
    tmp_path: Path,
) -> None:
    result = _run_import_check(tmp_path, declared="0.9", installed="1.0")

    assert result.returncode != 0
    assert "0.9" in result.stderr
    assert "1.0" in result.stderr
    assert "fake-dist" in result.stderr


def test_the_import_check_passes_a_package_that_declares_no_version(tmp_path: Path) -> None:
    """Four stack packages declare no ``__version__``; the metadata is then the only version."""
    result = _run_import_check(tmp_path, declared=None)

    assert result.returncode == 0, result.stderr


def test_the_import_check_fails_a_listed_module_that_does_not_import(tmp_path: Path) -> None:
    result = _run_import_check(tmp_path, declared="1.0", modules="fakepkg fakepkg.missing")

    assert result.returncode != 0
    assert "fakepkg.missing" in result.stderr


def test_the_import_check_reads_the_installed_wheel_not_the_source_tree(tmp_path: Path) -> None:
    """The check runs in the repository's root.

    There, a flat-layout package would shadow the wheel.
    """
    result = _run_import_check(tmp_path, declared="1.0", source_version="9.9")

    assert result.returncode == 0, result.stderr


# The jobs that install the project's environment, and the Python each installs it on.
# Security and coverage run isolated tools via `uvx` without syncing the project environment.
FIRST_PYTHON = "${{ fromJSON(inputs.python-versions)[0] }}"
ENVIRONMENT_PYTHON = {
    "lint": FIRST_PYTHON,
    "test": "${{ matrix.python-version }}",
    "shards": FIRST_PYTHON,
    "docs": FIRST_PYTHON,
}


def _install_step(job: str) -> dict[str, Any]:
    return next(step for step in _steps(job) if "uv sync --locked" in str(step.get("run", "")))


@pytest.mark.parametrize(("job", "python"), sorted(ENVIRONMENT_PYTHON.items()))
def test_each_environment_job_names_its_python_once_in_uv_python(job: str, python: str) -> None:
    """``UV_PYTHON`` on the job is the only place its Python is named.

    A caller's tracked ``.python-version`` is the interpreter request of every uv project command,
    and ``uv sync`` replaces a venv made on another version, so ``uv venv --python`` alone is
    undone by the sync after it. ``UV_PYTHON`` applies to every uv command in the job.
    """
    install = _install_step(job)

    assert _jobs()[job]["env"]["UV_PYTHON"] == python
    assert "PYTHON" not in _env(install)
    assert "--python" not in install["run"]


def _running_python() -> str:
    return f"{sys.version_info.major}.{sys.version_info.minor}"


def _resolve(value: str) -> str:
    """The value a job's ``env`` entry takes on a runner testing the running Python."""
    known = {
        "${{ matrix.python-version }}": _running_python(),
        FIRST_PYTHON: _running_python(),
        "${{ inputs.sync-args }}": "",
        "${{ inputs.docs-sync-args }}": "",
        "${{ secrets.git-token }}": "",
    }
    if "${{" not in value:
        return value
    assert value in known, f"no runner value for {value}"
    return known[value]


def _run_install_step(
    tmp_path: Path, job: str, *, pinned: str
) -> tuple[subprocess.CompletedProcess[str], Path]:
    """Run ``job``'s install step, as the runner does, in a project pinning ``pinned``.

    The project has no dependencies, so uv works offline against the running interpreter. A
    ``uv`` shim first on ``PATH`` stubs the two calls a runner makes over the network or with
    the docs toolchain: ``uv python install`` and the docs job's ``mkdocs build``. Every other
    call reaches the real uv.
    """
    real_uv = shutil.which("uv")
    assert real_uv is not None, "the gates need uv on PATH"
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text(
        '[project]\nname = "fixture"\nversion = "0"\nrequires-python = ">=3.10"\n',
        encoding="utf-8",
    )
    (project / ".python-version").write_text(f"{pinned}\n", encoding="utf-8")
    (project / "mkdocs.yml").write_text("site_name: fixture\n", encoding="utf-8")
    shim = tmp_path / "shim"
    shim.mkdir(parents=True)
    (shim / "uv").write_text(
        "#!/usr/bin/env bash\n"
        'if [ "$1 $2" = "python install" ]; then exit 0; fi\n'
        'if [ "$1 $2 $3" = "run --no-sync mkdocs" ]; then exit 0; fi\n'
        f'exec "{real_uv}" "$@"\n',
        encoding="utf-8",
    )
    (shim / "uv").chmod(0o755)
    # The interpreter under the test's venv, first on PATH so uv finds the running version.
    base = Path(sys.base_prefix) / "bin"
    # The runner's own uv settings stay out: substrax's test job sets UV_PYTHON, and an inherited
    # one would hold the venv's Python whatever the step under test does.
    env = {key: value for key, value in os.environ.items() if not key.startswith("UV_")}
    env.pop("VIRTUAL_ENV", None)
    env.update(
        PATH=os.pathsep.join([str(shim), str(base), env.get("PATH", "")]),
        UV_CACHE_DIR=str(tmp_path / "cache"),
        UV_OFFLINE="1",
        UV_PYTHON_DOWNLOADS="never",
    )
    env.update({key: _resolve(value) for key, value in (_jobs()[job].get("env") or {}).items()})
    step = _install_step(job)
    env.update({key: _resolve(value) for key, value in _env(step).items()})
    locked = subprocess.run(  # noqa: S603  # nosec B603 - uv with fixed arguments
        [real_uv, "lock", "--python", _running_python()],
        cwd=project,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert locked.returncode == 0, locked.stderr
    bash = [shutil.which("bash") or "bash", "--noprofile", "--norc", "-eo", "pipefail", "-c"]
    result = subprocess.run(  # noqa: S603  # nosec B603 - bash running the workflow's own step
        [*bash, str(step["run"])],
        cwd=project,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return result, project / ".venv" / "bin" / "python"


@pytest.mark.parametrize("job", sorted(ENVIRONMENT_PYTHON))
def test_each_environment_job_installs_on_its_python_whatever_python_version_says(
    tmp_path: Path, job: str
) -> None:
    """A caller's ``.python-version`` naming another Python does not move the job's venv.

    The fixture pins 3.99, which no runner has: a step whose ``uv sync`` follows the file fails
    there, and one that holds the job's Python builds its venv on the running interpreter.
    """
    result, python = _run_install_step(tmp_path, job, pinned="3.99")

    assert result.returncode == 0, result.stderr
    version = subprocess.run(  # noqa: S603  # nosec B603 - the venv's python with fixed arguments
        [python, "-c", "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert version == _running_python()


def test_the_docs_build_strictly_on_the_slim_runner_when_enabled() -> None:
    spec = _jobs()["docs"]
    docs = next(step for step in _steps("docs") if "mkdocs build" in str(step.get("run", "")))

    assert spec["runs-on"] == "${{ inputs.slim-os }}"
    assert "inputs.has-docs" in spec["if"]
    assert "mkdocs build --strict" in docs["run"]
    assert _env(docs)["DOCS_SYNC_ARGS"] == "${{ inputs.docs-sync-args }}"
    assert docs["run"].index("unset GH_TOKEN") < docs["run"].index("mkdocs build")


def test_jax_compilation_cache_is_opt_in_and_writes_only_from_main_first_shard() -> None:
    """Opt-in XLA persistent cache restores read-only on PRs and saves only from the first shard
    on push so parallel shards never race-upload duplicate caches past GitHub's 10 GiB cap."""
    declared = _workflow()["on"]["workflow_call"]["inputs"]["jax-cache"]
    steps = _steps("test")
    pr_restore = next(
        step
        for step in steps
        if str(step.get("uses", "")).startswith("actions/cache/restore@")
        and "jax-cache" in str(step.get("with", {}).get("path", ""))
    )
    main_cache = next(
        step
        for step in steps
        if str(step.get("uses", "")).startswith("actions/cache@")
        and "jax-cache" in str(step.get("with", {}).get("path", ""))
    )

    assert declared["type"] == "boolean"
    assert declared["default"] == "false"
    assert pr_restore["if"] == "${{ inputs.jax-cache && github.event_name != 'push' }}"
    assert main_cache["if"] == (
        "${{ inputs.jax-cache && github.event_name == 'push'"
        " && matrix.group == fromJSON(inputs.test-shards)[0] }}"
    )


def test_no_script_interpolates_an_input() -> None:
    """An input reaches a script through `env`.

    Never as `${{ }}` text the shell would run as code.
    """
    interpolated = [
        f"{name}: {step.get('name', step['run'][:40])}"
        for name, job in _jobs().items()
        for step in job.get("steps", [])
        if "run" in step and "${{" in str(step["run"])
    ]

    assert interpolated == []


def test_no_script_uses_bash_4_only_mapfile_or_readarray() -> None:
    """macOS runners ship Bash 3.2, where ``mapfile`` and ``readarray`` are unavailable."""
    offending = [
        f"{name}: {step.get('name', step['run'][:40])}"
        for name, job in _jobs().items()
        for step in job.get("steps", [])
        if "run" in step and re.search(r"\b(?:mapfile|readarray)\b", str(step["run"]))
    ]

    assert offending == []


def test_it_uses_no_stack_repository_but_substrax() -> None:
    others = [
        use
        for use in _uses()
        if use.startswith(STACK_OWNERS) and not use.startswith("avitai/substrax/")
    ]

    assert others == []


def test_every_setup_uv_installs_the_pinned_uv_and_prunes_its_cache() -> None:
    inputs = _workflow()["on"]["workflow_call"]["inputs"]
    setups = [
        step["with"]
        for job in _jobs().values()
        for step in job.get("steps", [])
        if str(step.get("uses", "")).startswith("astral-sh/setup-uv@")
    ]

    assert re.fullmatch(r"\d+\.\d+\.\d+", inputs["uv-version"]["default"])
    assert len(setups) == len(JOBS)
    for spec in setups:
        assert spec["version"] == "${{ inputs.uv-version }}"
        assert spec["prune-cache"] == "true"


def _wheel_install_step() -> dict[str, Any]:
    return next(step for step in _steps("build") if "uv pip install" in str(step.get("run", "")))


def _all_install_steps() -> dict[str, dict[str, Any]]:
    return {
        **{job: _install_step(job) for job in ENVIRONMENT_PYTHON},
        "build": _wheel_install_step(),
    }


def test_git_token_reaches_only_the_dependency_install_steps() -> None:
    """The optional ``git-token`` secret stays scoped to steps that fetch locked dependencies.

    Downstream steps (``pytest``, ``pre-commit``, ``bandit``, ``pyright``, and the isolated wheel
    import) run against the already-installed environment and never inherit the token.
    """
    install_steps = _all_install_steps()

    for job, step in install_steps.items():
        assert _env(step).get("GH_TOKEN") == "${{ secrets.git-token }}", job
        for other in _steps(job):
            if other == step:
                continue
            assert "GH_TOKEN" not in _env(other), f"{job}: {other.get('name')}"
            assert "git-token" not in str(other), f"{job}: {other.get('name')}"


def _run_shimmed_install(
    tmp_path: Path,
    job: str,
    *,
    gh_auth: str,
    locked_wheel_deps: str = "false",
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    """Run one job's install step with ``gh`` and ``uv`` replaced by call recorders."""
    shim = tmp_path / "shim"
    shim.mkdir(parents=True)
    record = tmp_path / "calls"
    for tool in ("gh", "uv"):
        (shim / tool).write_text(
            f'#!/usr/bin/env bash\nprintf \'%s\\n\' "{tool} $*" >> "$RECORD"\n',
            encoding="utf-8",
        )
        (shim / tool).chmod(0o755)
    project = tmp_path / "project"
    project.mkdir()
    (project / "mkdocs.yml").write_text("site_name: fixture\n", encoding="utf-8")
    (project / "dist").mkdir()
    (project / "dist" / "demo-0.1.0-py3-none-any.whl").write_text("", encoding="utf-8")
    step = _all_install_steps()[job]
    runner_temp = tmp_path / "runner_temp"
    runner_temp.mkdir()
    env = {
        "PATH": os.pathsep.join([str(shim), os.environ.get("PATH", "")]),
        "RECORD": str(record),
        "RUNNER_TEMP": str(runner_temp),
        "UV_PYTHON": "3.12",
        "PYTHON": "3.12",
        "SYNC_ARGS": "--extra dev",
        "DOCS_SYNC_ARGS": "--extra docs",
        "LOCKED_WHEEL_DEPS": locked_wheel_deps,
        "GH_TOKEN": gh_auth,
    }
    bash = [shutil.which("bash") or "bash", "--noprofile", "--norc", "-eo", "pipefail", "-c"]
    result = subprocess.run(  # noqa: S603  # nosec B603 - bash running the workflow's own step
        [*bash, str(step["run"])],
        cwd=project,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    calls = record.read_text(encoding="utf-8").splitlines() if record.exists() else []
    return result, calls


@pytest.mark.parametrize("job", sorted((*ENVIRONMENT_PYTHON, "build")))
def test_each_install_step_configures_git_auth_only_when_git_token_is_set(
    tmp_path: Path, job: str
) -> None:
    """Callers without private dependencies pass no token and never invoke ``gh``; callers with
    ``git-token`` configure ``gh`` as git's credential helper before ``uv`` fetches anything."""
    without_token, calls_without = _run_shimmed_install(tmp_path / "empty", job, gh_auth="")
    with_token, calls_with = _run_shimmed_install(tmp_path / "set", job, gh_auth="present")

    assert without_token.returncode == 0, without_token.stderr
    assert with_token.returncode == 0, with_token.stderr
    assert not any(call.startswith("gh ") for call in calls_without), calls_without
    assert calls_with[0] == "gh auth setup-git --hostname github.com", calls_with


def test_build_installs_wheel_with_locked_constraints_by_default_and_allows_unpinned_opt_out(
    tmp_path: Path,
) -> None:
    """PR build verification constrains the wheel install to exported non-dev lockfile versions
    via ``-c`` by default so day-0 external PyPI uploads cannot break unrelated PRs while still
    validating wheel metadata; callers can opt into unpinned PyPI resolution with
    ``locked-wheel-deps: false``."""
    declared = _workflow()["on"]["workflow_call"]["inputs"]["locked-wheel-deps"]
    step = _wheel_install_step()
    assert declared["type"] == "boolean"
    assert declared["default"] == "true"
    assert _env(step)["LOCKED_WHEEL_DEPS"] == "${{ inputs.locked-wheel-deps }}"

    default_res, default_calls = _run_shimmed_install(
        tmp_path / "default", "build", gh_auth="", locked_wheel_deps="true"
    )
    unpinned_res, unpinned_calls = _run_shimmed_install(
        tmp_path / "unpinned", "build", gh_auth="", locked_wheel_deps="false"
    )

    assert default_res.returncode == 0, default_res.stderr
    assert unpinned_res.returncode == 0, unpinned_res.stderr
    assert any(
        call.startswith(
            "uv export --frozen --no-dev --no-emit-project --no-hashes --no-header --output-file "
        )
        for call in default_calls
    ), default_calls
    assert default_calls[-1].startswith("uv pip install -c ")
    assert default_calls[-1].endswith(" dist/demo-0.1.0-py3-none-any.whl")
    assert not any("uv export" in call for call in unpinned_calls), unpinned_calls
    assert unpinned_calls[-1] == "uv pip install dist/demo-0.1.0-py3-none-any.whl"


@pytest.mark.parametrize("job", ["lint", "test", "shards", "coverage", "security", "docs"])
def test_only_build_runs_the_build_job_alone(job: str) -> None:
    """``only-build: true`` skips every non-build job so release/canary callers run build alone."""
    declared = _workflow()["on"]["workflow_call"]["inputs"]["only-build"]
    assert declared["type"] == "boolean"
    assert declared["default"] == "false"
    assert "!inputs.only-build" in _jobs()[job]["if"]
    assert "only-build" not in _jobs()["build"].get("if", "")


def _install_fake_wheel(
    env_dir: Path,
    *,
    declared: str | None,
    installed: str = "1.0",
) -> None:
    """Create a minimal venv at ``env_dir`` with ``fakepkg`` installed as ``fake-dist``."""
    venv.EnvBuilder(with_pip=False, symlinks=True).create(env_dir)
    purelib = Path(
        subprocess.run(  # noqa: S603  # nosec B603 - the venv's python with fixed arguments
            [
                env_dir / "bin" / "python",
                "-c",
                "import sysconfig; print(sysconfig.get_path('purelib'))",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )
    (purelib / "fakepkg").mkdir()
    (purelib / "fakepkg" / "__init__.py").write_text(
        "" if declared is None else f'__version__ = "{declared}"\n', encoding="utf-8"
    )
    metadata = purelib / f"fake_dist-{installed}.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: fake-dist\nVersion: {installed}\n", encoding="utf-8"
    )


def test_build_runs_unlocked_fresh_install_with_no_config_on_release_and_schedule(
    tmp_path: Path,
) -> None:
    """Build runs an unlocked fresh wheel install (``--no-config``, no ``-c``) on releases,
    schedules, manual dispatches, and ``only-build`` runs (never ordinary pull requests), and
    checks both ``clean`` and ``fresh`` through the single shared import step."""
    steps = _steps("build")
    unlocked = next(
        (step for step in steps if "--no-config" in str(step.get("run", ""))),
        None,
    )
    assert unlocked is not None, "build has no unlocked --no-config wheel install step"
    import_steps = [step for step in steps if "importlib.metadata" in str(step.get("run", ""))]
    assert len(import_steps) == 1, "import and version check must not be duplicated in build"
    upload_idx = next(
        i
        for i, step in enumerate(steps)
        if str(step.get("uses", "")).startswith("actions/upload-artifact@")
    )
    assert (
        steps.index(_wheel_install_step())
        < steps.index(unlocked)
        < steps.index(_import_check())
        < upload_idx
    )

    cond = str(unlocked.get("if", ""))
    assert "inputs.only-build" in cond
    assert "github.event_name == 'release'" in cond
    assert "github.event_name == 'schedule'" in cond
    assert "github.event_name == 'workflow_dispatch'" in cond
    assert "pull_request" not in cond
    assert "GH_TOKEN" not in _env(unlocked)

    run_script = str(unlocked["run"])
    assert "--no-config" in run_script
    assert "--refresh" in run_script
    assert " -c " not in run_script
    assert "uv export" not in run_script

    # Shim uv on the unlocked install step to confirm no constraints file is passed.
    shim = tmp_path / "shim"
    shim.mkdir()
    record = tmp_path / "calls"
    (shim / "uv").write_text(
        '#!/usr/bin/env bash\nprintf \'%s\\n\' "uv $*" >> "$RECORD"\n',
        encoding="utf-8",
    )
    (shim / "uv").chmod(0o755)
    runner_temp = tmp_path / "runner_temp"
    runner_temp.mkdir()
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text('[project]\nname = "fake-dist"\n', encoding="utf-8")
    (project / "dist").mkdir()
    (project / "dist" / "fake_dist-1.0-py3-none-any.whl").write_text("", encoding="utf-8")
    bash = [shutil.which("bash") or "bash", "--noprofile", "--norc", "-eo", "pipefail", "-c"]
    install_res = subprocess.run(  # noqa: S603  # nosec B603 - workflow step on fixture
        [*bash, run_script],
        cwd=project,
        env={
            "PATH": os.pathsep.join([str(shim), os.environ.get("PATH", "")]),
            "RECORD": str(record),
            "RUNNER_TEMP": str(runner_temp),
            "PYTHON": "3.12",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert install_res.returncode == 0, install_res.stderr
    calls = record.read_text(encoding="utf-8").splitlines()
    assert any(
        call.startswith("uv pip install ") and "--no-config" in call and " -c " not in call
        for call in calls
    ), calls

    # Shared import step: passes when both clean and fresh hold valid installs, and fails when
    # fresh is broken even though clean is healthy.
    both_runner = tmp_path / "both_ok"
    _install_fake_wheel(both_runner / "clean", declared="1.0")
    _install_fake_wheel(both_runner / "fresh", declared="1.0")
    passing = subprocess.run(  # noqa: S603  # nosec B603 - workflow step on fixture
        [*bash, str(_import_check()["run"])],
        cwd=project,
        env={
            **os.environ,
            "RUNNER_TEMP": str(both_runner),
            "PACKAGE": "fakepkg",
            "MODULES": "fakepkg",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert passing.returncode == 0, passing.stderr

    broken_fresh = tmp_path / "broken_fresh"
    _install_fake_wheel(broken_fresh / "clean", declared="1.0")
    venv.EnvBuilder(with_pip=False, symlinks=True).create(broken_fresh / "fresh")
    failing = subprocess.run(  # noqa: S603  # nosec B603 - workflow step on fixture
        [*bash, str(_import_check()["run"])],
        cwd=project,
        env={
            **os.environ,
            "RUNNER_TEMP": str(broken_fresh),
            "PACKAGE": "fakepkg",
            "MODULES": "fakepkg",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert failing.returncode != 0
    assert "fakepkg" in failing.stderr
