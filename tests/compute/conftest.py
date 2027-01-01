"""Shared fixtures for compute worker tests."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace

import pytest

from substrax.compute import worker


@pytest.fixture
def expire_worker_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[[Callable[[], bool]], None]:
    """Return a helper that expires the worker's clock once ``condition`` holds."""

    def _expire_when(condition: Callable[[], bool]) -> None:
        real_time = worker.time

        def monotonic() -> float:
            return real_time.monotonic() + (3600.0 if condition() else 0.0)

        monkeypatch.setattr(
            worker,
            "time",
            SimpleNamespace(monotonic=monotonic, perf_counter=real_time.perf_counter),
        )

    return _expire_when
