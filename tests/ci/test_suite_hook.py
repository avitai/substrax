"""The commit hook that runs the suite names its workers and shows its order.

The suite runs in a shuffled order under pytest-randomly. A failure that depends on the order can
be repeated only with the seed, which pytest prints in its header; `-q` and `--no-header` both
remove the header. The worker count is written out, since `-n auto` would size the run from the
machine it happens to be on.
"""

from __future__ import annotations

import shlex
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]


def _suite_hook_arguments() -> list[str]:
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    entries = [
        hook["entry"]
        for repository in config["repos"]
        for hook in repository["hooks"]
        if hook["id"] == "pytest"
    ]
    assert len(entries) == 1, entries
    return shlex.split(entries[0])


def test_the_suite_hook_runs_a_stated_number_of_workers() -> None:
    arguments = _suite_hook_arguments()

    assert "-n" in arguments, arguments
    workers = arguments[arguments.index("-n") + 1]
    assert workers.isdigit(), workers
    assert int(workers) > 1


def test_the_suite_hook_keeps_the_header_that_carries_the_shuffle_seed() -> None:
    arguments = _suite_hook_arguments()

    assert "-q" not in arguments
    assert "--quiet" not in arguments
    assert "--no-header" not in arguments
