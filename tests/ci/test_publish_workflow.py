"""The publishing workflow releases the distributions CI built and checked, never its own build."""

from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path
from typing import Any, cast

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
PUBLISH_WORKFLOW = ROOT / ".github" / "workflows" / "publish.yml"
CHECK_RELEASE_ACTION = ROOT / ".github" / "actions" / "check-release"
RELEASING_DOC = ROOT / "RELEASING.md"
ARTIFACT = "python-package-distributions"
PUBLISHERS = ("publish-testpypi", "publish-pypi")
# What building distributions looks like in a step; the gates' Build job does it for publish.yml.
BUILDS = re.compile(
    r"\bpython -m build\b|\buv build\b|\bactions/setup-python@|\bactions/upload-artifact@"
)


def _load_publish_workflow() -> dict[str, Any]:
    # BaseLoader builds only strings, lists and dicts (no object construction), and it is
    # the one loader that keeps the `on:` key a string instead of the YAML 1.1 boolean.
    return cast(dict[str, Any], yaml.load(PUBLISH_WORKFLOW.read_text(), Loader=yaml.BaseLoader))  # noqa: S506


def _jobs() -> dict[str, Any]:
    return _load_publish_workflow()["jobs"]


def test_publish_workflow_does_not_create_releases_on_push() -> None:
    """No commit or tag push should create a GitHub release by itself."""
    workflow = _load_publish_workflow()

    assert "push" not in workflow["on"]


def test_a_release_runs_ci_on_the_released_commit_first() -> None:
    """The gates, the Orbax-floor tests and the derived status all run before anything publishes."""
    assert _jobs()["validate"]["uses"] == "./.github/workflows/ci.yml"


def _builds(step: dict[str, Any]) -> bool:
    """Whether a step builds distributions; a comment line, in shell or Python, runs nothing."""
    commands = [
        line for line in str(step.get("run", "")).splitlines() if not line.lstrip().startswith("#")
    ]
    return bool(BUILDS.search(" ".join([str(step.get("uses", "")), *commands])))


@pytest.mark.parametrize(
    ("step", "builds"),
    [
        ({"run": "uv build\ntwine check dist/*"}, True),
        ({"run": "python -m build --sdist"}, True),
        ({"uses": "actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9"}, True),
        ({"run": "  # the .gitignore uv build writes\nls dist"}, False),
    ],
)
def test_a_build_step_is_told_from_a_comment_naming_one(
    step: dict[str, Any], *, builds: bool
) -> None:
    assert _builds(step) is builds


def test_the_publishing_workflow_builds_nothing_itself() -> None:
    """A release ships the distributions CI built and checked, not a second build of its own."""
    building = [
        f"{name}: {step.get('uses', step.get('run', ''))}"
        for name, job in _jobs().items()
        for step in job.get("steps", [])
        if _builds(step)
    ]

    assert building == []


@pytest.mark.parametrize("job", PUBLISHERS)
def test_each_index_receives_the_distributions_ci_built(job: str) -> None:
    spec = _jobs()[job]
    needs = spec["needs"] if isinstance(spec["needs"], list) else [spec["needs"]]
    download = next(
        step
        for step in spec["steps"]
        if str(step.get("uses", "")).startswith("actions/download-artifact@")
    )

    assert "validate" in needs
    assert download["with"]["name"] == ARTIFACT
    assert download["with"]["path"] == "dist/"


def test_manual_release_target_generates_release_notes() -> None:
    """Only an explicit manual release target should generate release notes."""
    workflow = _load_publish_workflow()

    workflow_inputs: dict[str, Any] = workflow["on"]["workflow_dispatch"]["inputs"]
    target_options: list[str] = workflow_inputs["target"]["options"]
    release_job: dict[str, Any] = workflow["jobs"]["create-github-release"]
    release_step: dict[str, Any] = release_job["steps"][-1]

    assert "github-release" in target_options
    assert "version_tag" in workflow_inputs
    assert release_job["needs"] == "check-release"
    assert release_job["if"] == (
        "github.event_name == 'workflow_dispatch' && github.event.inputs.target == 'github-release'"
    )
    assert release_job["permissions"]["contents"] == "write"
    assert re.fullmatch(r"softprops/action-gh-release@[0-9a-f]{40}", release_step["uses"])
    assert release_step["with"]["generate_release_notes"] == "true"
    assert release_step["with"]["tag_name"] == "${{ github.event.inputs.version_tag }}"


def _load_check_release_action() -> dict[str, Any]:
    return cast(
        dict[str, Any],
        yaml.load((CHECK_RELEASE_ACTION / "action.yml").read_text(), Loader=yaml.BaseLoader),  # noqa: S506
    )


def test_every_release_checks_the_distributions_ci_built_against_its_tag() -> None:
    """A release or a PyPI run checks the version first; a TestPyPI trial may run from any ref."""
    check = _jobs()["check-release"]
    steps = check["steps"]
    checkout_idx = next(
        idx
        for idx, step in enumerate(steps)
        if str(step.get("uses", "")).startswith("actions/checkout@")
    )
    download = next(
        step for step in steps if str(step.get("uses", "")).startswith("actions/download-artifact@")
    )
    verify_idx, verify = next(
        (idx, step)
        for idx, step in enumerate(steps)
        if step.get("name") == "The version matches the tag"
    )

    assert checkout_idx < verify_idx, "local composite action requires checkout first"
    assert check["needs"] == "validate"
    assert check["if"] == (
        "github.event_name == 'release' || github.event.inputs.target == 'pypi' || "
        "github.event.inputs.target == 'github-release'"
    )
    assert download["with"] == {"name": ARTIFACT, "path": "dist/"}
    assert verify["uses"] == "./.github/actions/check-release"
    assert verify["with"] == {
        "target": "${{ github.event.inputs.target }}",
        "version-tag": "${{ github.event.inputs.version_tag }}",
    }
    assert "run" not in verify


def test_check_release_action_passes_inputs_through_env_never_run_interpolation() -> None:
    """The composite action wires inputs via env: so untrusted inputs never enter shell syntax."""
    action = _load_check_release_action()
    inputs = action["inputs"]
    step = action["runs"]["steps"][0]

    assert set(inputs) == {
        "dist-dir",
        "run-ref",
        "target",
        "version-tag",
        "require-version-tag-for",
    }
    assert inputs["dist-dir"]["default"] == "dist"
    assert inputs["run-ref"]["default"] == "${{ github.ref }}"
    assert inputs["require-version-tag-for"]["default"] == "github-release"
    assert set(step["env"]) == {
        "DIST_DIR",
        "RUN_REF",
        "TARGET",
        "RELEASE_TAG",
        "REQUIRE_VERSION_TAG_FOR",
    }
    assert "${{" not in step["run"]


def _distributions(directory: Path, wheel: str, sdist: str | None, subdir: str = "dist") -> Path:
    """Write ``dist/`` as ``uv build`` does: a wheel, an sdist and the ``.gitignore`` it adds."""
    dist = directory / subdir
    dist.mkdir()
    # uv build writes this into its output directory; publishing uploads only dist/*, so a
    # hidden file is never a distribution.
    (dist / ".gitignore").write_text("*")
    with zipfile.ZipFile(dist / f"substrax-{wheel}-py3-none-any.whl", "w") as archive:
        archive.writestr(
            f"substrax-{wheel}.dist-info/METADATA", f"Name: substrax\nVersion: {wheel}\n"
        )
    if sdist is None:
        return dist
    info = f"Name: substrax\nVersion: {sdist}\n".encode()
    with tarfile.open(dist / f"substrax-{sdist}.tar.gz", "w:gz") as archive:
        member = tarfile.TarInfo(f"substrax-{sdist}/PKG-INFO")
        member.size = len(info)
        archive.addfile(member, io.BytesIO(info))
    return dist


def _check_release(directory: Path, **env: str) -> subprocess.CompletedProcess[str]:
    """Run the composite action's command in ``directory`` with the run's context in ``env``."""
    step = _load_check_release_action()["runs"]["steps"][0]
    base_env = {
        "PATH": os.environ["PATH"],
        "GITHUB_ACTION_PATH": str(CHECK_RELEASE_ACTION),
        "DIST_DIR": "dist",
        "TARGET": "",
        "RELEASE_TAG": "",
        "REQUIRE_VERSION_TAG_FOR": "github-release",
    }
    return subprocess.run(  # noqa: S603  # nosec B603 - the action's own command on fixture files
        [shutil.which("bash") or "bash", "-e", "-o", "pipefail", "-c", step["run"]],
        cwd=directory,
        env=base_env | env,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    ("ref", "target", "release_tag"),
    [
        ("refs/tags/v0.1.23", "", ""),
        ("refs/tags/v0.1.23", "pypi", ""),
        ("refs/tags/v0.1.23", "github-release", "v0.1.23"),
    ],
)
def test_a_release_from_its_own_tag_passes(
    tmp_path: Path, ref: str, target: str, release_tag: str
) -> None:
    _distributions(tmp_path, "0.1.23", "0.1.23")

    result = _check_release(tmp_path, RUN_REF=ref, TARGET=target, RELEASE_TAG=release_tag)

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("ref", "target", "release_tag", "says"),
    [
        ("refs/tags/v0.1.22", "", "", "this run is on refs/tags/v0.1.22"),
        ("refs/heads/main", "pypi", "", "this run is on refs/heads/main"),
        ("refs/tags/v0.1.23", "github-release", "v0.1.24", "version_tag is 'v0.1.24'"),
        ("refs/tags/v0.1.23", "github-release", "", "version_tag is ''"),
    ],
)
def test_a_release_whose_tag_differs_from_its_version_stops(
    tmp_path: Path, ref: str, target: str, release_tag: str, says: str
) -> None:
    _distributions(tmp_path, "0.1.23", "0.1.23")

    result = _check_release(tmp_path, RUN_REF=ref, TARGET=target, RELEASE_TAG=release_tag)

    assert result.returncode != 0
    assert says in result.stderr


def test_distributions_that_disagree_on_their_version_stop(tmp_path: Path) -> None:
    _distributions(tmp_path, "0.1.23", "0.1.22")

    result = _check_release(tmp_path, RUN_REF="refs/tags/v0.1.23")

    assert result.returncode != 0
    assert "['0.1.22', '0.1.23']" in result.stderr


def test_a_release_with_no_distributions_stops(tmp_path: Path) -> None:
    (tmp_path / "dist").mkdir()

    result = _check_release(tmp_path, RUN_REF="refs/tags/v0.1.23")

    assert result.returncode != 0
    assert "a wheel and an sdist" in result.stderr


def test_a_release_missing_its_sdist_stops(tmp_path: Path) -> None:
    """The gates' Build makes both, and PyPI receives both."""
    _distributions(tmp_path, "0.1.23", None)

    result = _check_release(tmp_path, RUN_REF="refs/tags/v0.1.23")

    assert result.returncode != 0
    assert "a wheel and an sdist" in result.stderr


def test_a_file_publishing_would_upload_that_is_no_distribution_stops(tmp_path: Path) -> None:
    """Publishing uploads every visible file in dist/, so each must be a checked distribution."""
    (_distributions(tmp_path, "0.1.23", "0.1.23") / "notes.txt").write_text("not a package")

    result = _check_release(tmp_path, RUN_REF="refs/tags/v0.1.23")

    assert result.returncode != 0
    assert "notes.txt" in result.stderr


def test_custom_dist_dir_and_require_version_tag_for_are_honored(tmp_path: Path) -> None:
    """Callers can point the action at a custom directory and target name."""
    _distributions(tmp_path, "0.2.0", "0.2.0", subdir="artifacts")

    ok = _check_release(
        tmp_path,
        DIST_DIR="artifacts",
        RUN_REF="refs/tags/v0.2.0",
        TARGET="custom-release",
        RELEASE_TAG="v0.2.0",
        REQUIRE_VERSION_TAG_FOR="custom-release",
    )
    assert ok.returncode == 0, ok.stderr
    assert "releasing v0.2.0" in ok.stdout

    mismatch = _check_release(
        tmp_path,
        DIST_DIR="artifacts",
        RUN_REF="refs/tags/v0.2.0",
        TARGET="custom-release",
        RELEASE_TAG="v0.2.1",
        REQUIRE_VERSION_TAG_FOR="custom-release",
    )
    assert mismatch.returncode != 0
    assert "version_tag is 'v0.2.1'" in mismatch.stderr


def test_publish_pypi_waits_for_the_version_check_and_manual_release_creation() -> None:
    """PyPI publishing needs the checked tag, and a manual release waits for its GitHub Release."""
    publish_job: dict[str, Any] = _jobs()["publish-pypi"]

    assert publish_job["needs"] == ["validate", "check-release", "create-github-release"]
    assert publish_job["if"] == (
        "always() && needs.check-release.result == 'success' && "
        "(needs.create-github-release.result == 'success' || "
        "needs.create-github-release.result == 'skipped')"
    )


def test_releasing_docs_describe_generated_release_note_automation() -> None:
    """Human release docs should match the automated release path."""
    releasing = RELEASING_DOC.read_text()

    assert "No commit or tag push creates a release by itself" in releasing
    assert "softprops/action-gh-release" in releasing
    assert "generate_release_notes: true" in releasing
    assert "target=github-release" in releasing
    assert "runs CI" in releasing
    assert "refs/tags/v<version>" in releasing
