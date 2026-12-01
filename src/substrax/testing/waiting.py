"""Waiting for a condition in a test, with one deadline loop for the whole stack.

A test that waits for a file, a log line or a process to exit polls a condition until a deadline.
The loop reads the clock, so it lives here once, and a test tree reads no clock of its own. Where
the code under test can signal the test, ``threading.Condition.wait_for`` or
``subprocess.Popen.wait(timeout=...)`` waits without polling and is the better tool.

The loop is CPython's own test helper, ``test.support.sleeping_retry``
(``Lib/test/support/__init__.py``, v3.12.7): no sleep before the first evaluation, then a delay
that starts at 10 ms and doubles up to 1 s, and a failure when the time is up. A wait on a
condition with a generous bound removes the flakiness a fixed sleep only makes rarer (Luo et al.,
"An Empirical Analysis of Flaky Tests", FSE 2014, section 5.1.1).
"""

from __future__ import annotations

import time
from collections.abc import Callable


_INITIAL_DELAY_SECONDS = 0.010
_MAX_DELAY_SECONDS = 1.0


def wait_until(condition: Callable[[], bool], *, seconds: float, what: str) -> None:
    """Return once ``condition`` holds; fail if it has not within ``seconds``.

    The condition is evaluated at once, then after each delay, and once more at the deadline, so
    a condition that became true during the last sleep is still seen.

    Args:
        condition: Called with no arguments; a truthy result ends the wait.
        seconds: How long to wait, at least 0. Choose it generously: it bounds a failure, and a
            condition that holds sooner ends the wait sooner.
        what: What is awaited, for the failure's message.

    Raises:
        ValueError: If ``seconds`` is negative.
        TimeoutError: If the condition does not hold within ``seconds``.
    """
    if seconds < 0:
        raise ValueError(f"need seconds >= 0, got {seconds=}")
    deadline = time.monotonic() + seconds
    delay = _INITIAL_DELAY_SECONDS
    while (remaining := deadline - time.monotonic()) > 0:
        if condition():
            return
        time.sleep(min(delay, remaining))
        delay = min(2 * delay, _MAX_DELAY_SECONDS)
    if not condition():
        raise TimeoutError(f"{what} did not happen within {seconds:g} s")
