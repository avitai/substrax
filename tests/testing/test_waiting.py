"""The stack's one deadline loop: when it returns, when it fails, and how often it asks."""

from __future__ import annotations

import pytest

from substrax.testing.waiting import wait_until


def test_a_condition_that_holds_is_asked_once() -> None:
    asked: list[int] = []

    wait_until(lambda: not asked.append(1), seconds=60.0, what="the first answer")

    assert len(asked) == 1


def test_a_condition_that_comes_to_hold_ends_the_wait() -> None:
    asked: list[int] = []

    def third_time() -> bool:
        asked.append(1)
        return len(asked) >= 3

    wait_until(third_time, seconds=60.0, what="the third answer")

    assert len(asked) == 3


def test_a_condition_that_never_holds_fails_naming_what_was_awaited() -> None:
    asked: list[int] = []

    with pytest.raises(TimeoutError, match=r"the marker file did not happen within 0\.05 s"):
        wait_until(lambda: bool(asked.append(1)), seconds=0.05, what="the marker file")

    assert len(asked) >= 2


def test_the_delay_doubles_so_a_wait_does_not_spin() -> None:
    """Delays of 10, 20, 40 ms and the rest of 0.1 s: a handful of evaluations, not thousands."""
    asked: list[int] = []

    with pytest.raises(TimeoutError):
        wait_until(lambda: bool(asked.append(1)), seconds=0.1, what="nothing")

    assert len(asked) <= 6


def test_no_wait_still_asks_once() -> None:
    wait_until(lambda: True, seconds=0.0, what="an answer")
    with pytest.raises(TimeoutError):
        wait_until(lambda: False, seconds=0.0, what="an answer")


def test_a_negative_wait_is_refused() -> None:
    with pytest.raises(ValueError, match="seconds >= 0"):
        wait_until(lambda: True, seconds=-1.0, what="an answer")
