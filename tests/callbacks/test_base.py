"""Tests for the callback protocol and the dispatching list."""

from __future__ import annotations

from typing import Any

import pytest
from flax import nnx

from substrax.callbacks import BaseCallback, CallbackList, TrainerLike, TrainingCallback
from substrax.testing import by_package, counted_calls, per_iteration


class _Trainer:
    """The smallest thing that satisfies TrainerLike."""

    def __init__(self) -> None:
        self._model = nnx.Linear(1, 1, rngs=nnx.Rngs(0))

    @property
    def model(self) -> nnx.Module:
        return self._model


class _Recorder(BaseCallback):
    """Records every hook it receives, in order."""

    __slots__ = ("events", "name")

    def __init__(self, name: str, events: list[str]) -> None:
        self.name = name
        self.events = events

    def on_train_begin(self, _trainer: TrainerLike) -> None:
        self.events.append(f"{self.name}:train_begin")

    def on_epoch_end(self, _trainer: TrainerLike, epoch: int, logs: dict[str, Any]) -> None:
        self.events.append(f"{self.name}:epoch_end:{epoch}:{logs.get('loss')}")

    def on_validation_end(self, _trainer: TrainerLike, logs: dict[str, Any]) -> None:
        self.events.append(f"{self.name}:validation_end:{len(logs)}")


def test_base_callback_satisfies_the_protocol_and_is_a_no_op() -> None:
    callback = BaseCallback()
    trainer = _Trainer()
    assert isinstance(callback, TrainingCallback)
    assert isinstance(trainer, TrainerLike)
    callback.on_train_begin(trainer)
    callback.on_train_end(trainer)
    callback.on_epoch_begin(trainer, 0)
    callback.on_epoch_end(trainer, 0, {})
    callback.on_batch_begin(trainer, 0)
    callback.on_batch_end(trainer, 0, {})
    callback.on_validation_begin(trainer)
    callback.on_validation_end(trainer, {})


def test_callback_list_dispatches_in_registration_order() -> None:
    events: list[str] = []
    callbacks = CallbackList([_Recorder("a", events), _Recorder("b", events)])
    trainer = _Trainer()

    callbacks.on_train_begin(trainer)
    callbacks.on_epoch_end(trainer, 3, {"loss": 0.5})
    callbacks.on_validation_end(trainer, {"val_loss": 0.4})

    assert events == [
        "a:train_begin",
        "b:train_begin",
        "a:epoch_end:3:0.5",
        "b:epoch_end:3:0.5",
        "a:validation_end:1",
        "b:validation_end:1",
    ]


def test_callback_list_add_remove_len_and_iteration() -> None:
    events: list[str] = []
    first = _Recorder("a", events)
    second = _Recorder("b", events)
    callbacks = CallbackList()
    assert len(callbacks) == 0

    callbacks.add(first)
    callbacks.add(second)
    assert list(callbacks) == [first, second]

    callbacks.remove(first)
    assert list(callbacks) == [second]


def test_callback_list_never_shares_a_default_list() -> None:
    first = CallbackList()
    second = CallbackList()
    first.add(BaseCallback())
    assert len(second) == 0


def _starts_per_dispatch(callback_list: CallbackList) -> dict[str, int]:
    """The function starts one more ``on_batch_end`` dispatch adds.

    A counted block has starts of its own (its exit, the collector's callbacks), so a count is
    always the difference between two passes.
    """
    logs: dict[str, Any] = {}
    trainer = _Trainer()  # built before the block, so its construction is not counted

    def count(dispatches: int) -> dict[str, int]:
        with counted_calls(by_package("substrax", named=("substrax",))) as counts:
            for batch in range(dispatches):
                callback_list.on_batch_end(trainer, batch, logs)
        return dict(counts)

    return per_iteration(count, short=4, long=12)


def test_a_dispatch_to_no_callbacks_starts_the_list_method_alone() -> None:
    assert _starts_per_dispatch(CallbackList()) == {
        "substrax": 1,
        "substrax:CallbackList.on_batch_end": 1,
    }


@pytest.mark.parametrize("callbacks", [1, 10])
def test_each_callback_adds_its_own_hook_to_a_dispatch_and_nothing_else(callbacks: int) -> None:
    """Counted, so the dispatch cost is the same on any machine: one start per callback."""
    callback_list = CallbackList([BaseCallback() for _ in range(callbacks)])

    assert _starts_per_dispatch(callback_list) == {
        "substrax": 1 + callbacks,
        "substrax:CallbackList.on_batch_end": 1,
        "substrax:BaseCallback.on_batch_end": callbacks,
    }


def test_work_inside_a_hook_is_counted() -> None:
    """The counts above can fail: a hook defined outside the package adds its own start."""

    class Busy(BaseCallback):
        __slots__ = ()

        def on_batch_end(self, _trainer: TrainerLike, _batch: int, _logs: dict[str, Any]) -> None:
            super().on_batch_end(_trainer, _batch, _logs)

    assert _starts_per_dispatch(CallbackList([Busy()])) == {
        "substrax": 2,
        "substrax:CallbackList.on_batch_end": 1,
        "substrax:BaseCallback.on_batch_end": 1,
        "other": 1,
    }
