"""A task timeout must not leave descendants holding the worker's pipes."""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from substrax.compute import JobSpec, Task
from substrax.compute.local import LocalBackend
from substrax.compute.worker import run_job, TaskStatus
from substrax.runtime import JaxRuntime
from substrax.testing.waiting import wait_until


def test_timeout_reaps_the_task_process_group(
    tmp_path: Path,
    expire_worker_clock: Callable[[Callable[[], bool]], None],
) -> None:
    """An inherited stdout pipe must not extend the task's lifetime."""
    if os.name != "posix":
        pytest.skip("POSIX process groups")
    pid_file = tmp_path / "descendant.pid"
    tmp_pid = tmp_path / "descendant.pid.tmp"
    body = (
        "import os, subprocess, sys, time; from pathlib import Path; "
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        f"Path({str(tmp_pid)!r}).write_text(str(p.pid), encoding='utf-8'); "
        f"os.replace({str(tmp_pid)!r}, {str(pid_file)!r}); "
        "time.sleep(60)"
    )
    job = JobSpec(
        name="tree",
        tasks=(Task(name="child", argv=("python", "-c", body), timeout_seconds=60.0),),
        timeout_seconds=120.0,
        runtime=JaxRuntime(platforms=("cpu",)),
    )
    expire_worker_clock(pid_file.exists)
    try:
        result = run_job(job, project=tmp_path, outputs=tmp_path / "outputs", echo=False)
        (outcome,) = result.tasks
        assert pid_file.exists(), "timeout must be exercised after the descendant starts"
        assert outcome.status is TaskStatus.TIMED_OUT
        assert outcome.seconds < 30.0
        descendant = int(pid_file.read_text(encoding="utf-8"))
        wait_until(lambda: not _running(descendant), seconds=3, what="the descendant's end")
    finally:
        if pid_file.exists():
            with contextlib.suppress(ProcessLookupError):
                os.kill(int(pid_file.read_text(encoding="utf-8")), signal.SIGKILL)


@pytest.mark.parametrize("ignore_term", [False, True])
def test_local_cancel_stops_task_and_descendant(tmp_path: Path, ignore_term: bool) -> None:
    """Cancellation must stop actual processes, including TERM-resistant children."""

    if os.name != "posix":
        pytest.skip("POSIX local backend")
    marker = tmp_path / "pids.json"
    tmp_marker = tmp_path / "pids.json.tmp"
    body = (
        "import json,os,signal,subprocess,sys,time; from pathlib import Path; "
        + ("signal.signal(signal.SIGTERM,signal.SIG_IGN); " if ignore_term else "")
        + "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); "
        + f"Path({str(tmp_marker)!r}).write_text("
        + "json.dumps([os.getpid(),child.pid]),encoding='utf-8'); "
        + f"os.replace({str(tmp_marker)!r},{str(marker)!r}); time.sleep(60)"
    )
    backend = LocalBackend({"python": sys.executable, "state_dir": str(tmp_path / "state")})
    spec = JobSpec(
        name="cancel-tree",
        timeout_seconds=30,
        tasks=(Task(name="tree", argv=("python", "-c", body), timeout_seconds=25),),
    )
    handle = backend.submit(spec, project=tmp_path)
    pids = []
    try:
        wait_until(marker.exists, seconds=10, what="the task's start")
        pids = json.loads(marker.read_text())
        backend.cancel(handle)
        wait_until(
            lambda: not any(_running(pid) for pid in pids),
            seconds=3,
            what="the end of the cancelled task's process tree",
        )
    finally:
        for pid in [*pids, int(handle.details["pid"])]:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)


def _running(pid: int) -> bool:
    state = subprocess.run(  # noqa: S603 - numeric PID of this test's child
        ["ps", "-o", "stat=", "-p", str(pid)],  # noqa: S607 - POSIX ps
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return bool(state) and not state.startswith("Z")
