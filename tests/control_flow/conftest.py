"""Fixtures for the control-flow tests: the reference suite's configuration and key fixture.

Ported from ``patrick-kidger/equinox`` (``b112222``, Apache-2.0, ``tests/conftest.py:1-21`` and
``equinox/internal/_getkey.py``). The reference sets its configuration process-wide; here each
setting is scoped to the tests in this directory.
"""

from __future__ import annotations

import random
import typing
from collections.abc import Callable, Iterator

import jax
import jax.random as jr
import pytest


@pytest.fixture(autouse=True)
def testing_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    """Enable the loop's internal run-time checks and its diagnostic prints."""
    monkeypatch.setattr(typing, "TESTING", True, raising=False)


@pytest.fixture(autouse=True)
def strict_promotion() -> Iterator[None]:
    """Strict dtype promotion and no implicit rank promotion, as the reference tests run."""
    with jax.numpy_dtype_promotion("strict"), jax.numpy_rank_promotion("raise"):
        yield


@pytest.fixture
def getkey() -> Callable[[], jax.Array]:
    """A fresh key on each call, folded from a seed drawn once per test."""
    key = jr.PRNGKey(random.randint(0, 2**31 - 1))  # noqa: S311  # a test seed, not a secret
    call = 0

    def _getkey() -> jax.Array:
        nonlocal call
        call += 1
        return jr.fold_in(key, call)

    return _getkey
