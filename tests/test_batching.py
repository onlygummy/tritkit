import numpy as np
import pytest
import torch

from tritkit.data.batching import (
    draw_starts,
    get_batch,
    load_tokens,
    windows,
)
from tritkit.errors import DataError


def test_draw_starts_is_reproducible_and_in_range():
    data = np.arange(100, dtype=np.uint16)
    one = draw_starts(data, 8, 20, np.random.default_rng(7))
    two = draw_starts(data, 8, 20, np.random.default_rng(7))
    assert np.array_equal(one, two)
    assert one.min() >= 0 and one.max() < len(data) - 8 - 1


def test_windows_shift_targets():
    data = np.arange(50, dtype=np.uint16)
    starts = np.array([3, 10])
    x, y = windows(data, 8, starts, "cpu")

    assert x.shape == (2, 8)
    assert y.shape == (2, 8)
    assert x.dtype == torch.int64
    assert torch.equal(y, x + 1)


def test_short_data_is_rejected():
    data = np.arange(5, dtype=np.uint16)
    with pytest.raises(DataError):
        draw_starts(data, 8, 1, np.random.default_rng(0))


def test_get_batch_equals_draw_then_windows():
    data = np.arange(200, dtype=np.uint16)
    rng_one = np.random.default_rng(11)
    rng_two = np.random.default_rng(11)
    x, y = get_batch(data, 16, 4, "cpu", rng_one)
    starts = draw_starts(data, 16, 4, rng_two)
    ex, ey = windows(data, 16, starts, "cpu")

    assert torch.equal(x, ex)
    assert torch.equal(y, ey)


def test_missing_token_file_is_a_data_error(tmp_path):
    with pytest.raises(DataError):
        load_tokens(tmp_path / "absent.bin")
