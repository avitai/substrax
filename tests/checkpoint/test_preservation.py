"""Native Orbax V1 preservation composes newest and best without competing deletion loops."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax.numpy as jnp
import pytest

from substrax.checkpoint import BestMode, OrbaxCheckpointStore


@pytest.mark.parametrize("mode", ["min", "max"])
def test_newest_and_old_best_survive_reopen_and_a_better_checkpoint(
    tmp_path: Path, mode: BestMode
) -> None:
    for step in range(1, 8):
        score = float(step) if mode == "min" else -float(step)
        with OrbaxCheckpointStore(tmp_path, max_to_keep=5, best=("score", mode)) as store:
            store.save(
                step, {"model": {"weight": jnp.asarray(float(step))}}, metrics={"score": score}
            )
    with OrbaxCheckpointStore(tmp_path, max_to_keep=5, best=("score", mode)) as store:
        assert store.list_steps() == [1, 3, 4, 5, 6, 7]
        assert store.best_step("score", mode=mode) == 1
        better = -1.0 if mode == "min" else 1.0
        store.save(8, {"model": {"weight": jnp.asarray(8.0)}}, metrics={"score": better})
        assert store.list_steps() == [4, 5, 6, 7, 8]
        assert store.best_step("score", mode=mode) == 8


def test_unscored_checkpoints_do_not_replace_the_best(tmp_path: Path) -> None:
    with OrbaxCheckpointStore(tmp_path, max_to_keep=1, best=("score", "min")) as store:
        store.save(1, {"data_iterator": {"position": 1}}, metrics={"score": 1.0})
        store.save(2, {"data_iterator": {"position": 2}})
        store.save(3, {"data_iterator": {"position": 3}}, metrics={"other": 0.0})
        assert store.list_steps() == [1, 3]
    with OrbaxCheckpointStore(tmp_path, max_to_keep=1, best=("score", "min")) as store:
        assert store.best_step("score") == 1
        store.save(4, {"data_iterator": {"position": 4}}, metrics={"score": 2.0})
        assert store.list_steps() == [1, 4]


def test_keep_all_with_best_policy_keeps_every_checkpoint(tmp_path: Path) -> None:
    with OrbaxCheckpointStore(tmp_path, max_to_keep=None, best=("score", "min")) as store:
        for step in range(7):
            store.save(step, {"data_iterator": {"position": step}}, metrics={"score": float(step)})
        assert store.list_steps() == list(range(7))


def test_zero_newest_with_best_policy_keeps_only_the_best(tmp_path: Path) -> None:
    with OrbaxCheckpointStore(tmp_path, max_to_keep=0, best=("score", "min")) as store:
        store.save(1, {"data_iterator": {"position": 1}}, metrics={"score": 1.0})
        store.save(2, {"data_iterator": {"position": 2}}, metrics={"score": 2.0})
        assert store.list_steps() == [1]
        assert store.best_step("score") == 1


def test_equal_best_scores_preserve_the_newest_tie(tmp_path: Path) -> None:
    with OrbaxCheckpointStore(tmp_path, max_to_keep=1, best=("score", "min")) as store:
        for step in (1, 2):
            store.save(step, {"data_iterator": {"position": step}}, metrics={"score": 1.0})
        assert store.list_steps() == [2]
        assert store.best_step("score") == 2


@pytest.mark.parametrize("score", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_ranking_cannot_replace_a_valid_checkpoint(tmp_path: Path, score: float) -> None:
    with OrbaxCheckpointStore(tmp_path, max_to_keep=1, best=("score", "min")) as store:
        store.save(1, {"data_iterator": {"position": 1}}, metrics={"score": 1.0})
        with pytest.raises(ValueError, match="finite"):
            store.save(2, {"data_iterator": {"position": 2}}, metrics={"score": score})
        assert store.list_steps() == [1]
        assert store.best_step("score") == 1


@pytest.mark.parametrize("max_to_keep", [-1])
@pytest.mark.parametrize("best", [None, ("score", "min")])
def test_invalid_retention_value_is_refused_before_publication(
    tmp_path: Path, max_to_keep: Any, best: Any
) -> None:
    with (
        pytest.raises(ValueError, match="max_to_keep"),
        OrbaxCheckpointStore(tmp_path, max_to_keep=max_to_keep, best=best) as store,
    ):
        store.save(0, {"data_iterator": {"position": 0}}, metrics={"score": 1.0})
    assert not (tmp_path / "0").exists()


@pytest.mark.parametrize("max_to_keep", [True, False, 2.5])
@pytest.mark.parametrize("best", [None, ("score", "min")])
def test_invalid_retention_type_is_refused_before_publication(
    tmp_path: Path, max_to_keep: Any, best: Any
) -> None:
    with (
        pytest.raises(TypeError, match="max_to_keep"),
        OrbaxCheckpointStore(tmp_path, max_to_keep=max_to_keep, best=best) as store,
    ):
        store.save(0, {"data_iterator": {"position": 0}}, metrics={"score": 1.0})
    assert not (tmp_path / "0").exists()


@pytest.mark.parametrize("best", [("", "min"), ("   ", "max"), ("score", "sideways")])
def test_best_configuration_is_validated_before_storage(tmp_path: Path, best: Any) -> None:
    with pytest.raises(ValueError, match="best"):
        OrbaxCheckpointStore(tmp_path, best=best)


def test_reopening_with_a_different_best_metric_treats_prior_steps_as_unscored(
    tmp_path: Path,
) -> None:
    with OrbaxCheckpointStore(tmp_path, max_to_keep=1, best=("loss", "min")) as store:
        store.save(
            1, {"data_iterator": {"position": 1}}, metrics={"loss": 1.0, "aux": float("nan")}
        )
    with OrbaxCheckpointStore(tmp_path, max_to_keep=1, best=("val_loss", "min")) as reopened:
        reopened.save(2, {"data_iterator": {"position": 2}}, metrics={"val_loss": 0.5})
        reopened.save(3, {"data_iterator": {"position": 3}}, metrics={"val_loss": 0.8})
        assert reopened.list_steps() == [2, 3]
        assert reopened.best_step("val_loss") == 2
