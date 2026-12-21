"""Tests for even batch splitting across SPMD data-parallel shards."""

from __future__ import annotations

import pytest

from substrax.spmd import split_batch_evenly


def test_split_batch_evenly_valid_and_invalid_inputs() -> None:
    """split_batch_evenly divides evenly and rejects floats, bools, non-positive, and remainders."""
    assert split_batch_evenly(16, 4) == 4
    assert isinstance(split_batch_evenly(16, 4), int)
    assert split_batch_evenly(7, 1) == 7

    with pytest.raises(ValueError, match="divide evenly"):
        split_batch_evenly(15, 4)
    for bad_batch, bad_shards in [
        (0, 2),
        (8, 0),
        (True, 1),
        (4, False),
        (4.0, 2),
        (4, 2.0),
    ]:
        with pytest.raises(ValueError, match="positive int"):
            split_batch_evenly(bad_batch, bad_shards)  # type: ignore[arg-type]
