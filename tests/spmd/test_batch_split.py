"""Tests for even batch splitting across SPMD data-parallel shards."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from substrax.spmd import split_batch_evenly


def test_split_batch_evenly_valid_and_invalid_inputs() -> None:
    """split_batch_evenly divides evenly, accepts PEP 357 ints, and rejects bad types/values."""
    assert split_batch_evenly(16, 4) == 4
    assert type(split_batch_evenly(16, 4)) is int
    assert split_batch_evenly(7, 1) == 7

    np_out = split_batch_evenly(np.int64(16), np.int64(4))  # type: ignore[arg-type]
    assert type(np_out) is int
    assert np_out == 4

    jax_out = split_batch_evenly(jnp.int32(16), jnp.int32(4))  # type: ignore[arg-type]
    assert type(jax_out) is int
    assert jax_out == 4

    with pytest.raises(ValueError, match="divide evenly"):
        split_batch_evenly(15, 4)
    for bad_batch, bad_shards in [(0, 2), (8, 0), (-4, 2)]:
        with pytest.raises(ValueError, match="positive integer"):
            split_batch_evenly(bad_batch, bad_shards)
    for bad_batch, bad_shards in [
        (True, 1),
        (4, False),
        (4.0, 2),
        (4, 2.0),
    ]:
        with pytest.raises(TypeError):
            split_batch_evenly(bad_batch, bad_shards)  # type: ignore[arg-type]
