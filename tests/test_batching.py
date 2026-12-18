import numpy as np
import pytest
import torch

from tritkit.data.batching import (
    draw_starts,
    get_batch,
    load_mask,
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


def test_windows_shift_targets_and_mask_together():
    data = np.arange(50, dtype=np.uint16)
    mask = (np.arange(50) % 5).astype(np.uint8)
    starts = np.array([3, 10])
    x, y, weights = windows(data, 8, starts, "cpu", mask)

    assert x.shape == (2, 8)
    assert y.shape == (2, 8)
    assert x.dtype == torch.int64 and weights.dtype == torch.float32
    assert torch.equal(y, x + 1)
    assert torch.equal(weights, torch.from_numpy(
        np.stack([mask[s + 1:s + 9] for s in starts]).astype(np.float32)
    ))


def test_short_data_is_rejected():
    data = np.arange(5, dtype=np.uint16)
    with pytest.raises(DataError):
        draw_starts(data, 8, 1, np.random.default_rng(0))


def test_mismatched_mask_length_is_rejected():
    data = np.arange(50, dtype=np.uint16)
    mask = np.ones(40, dtype=np.uint8)
    with pytest.raises(DataError):
        windows(data, 8, np.array([3]), "cpu", mask)


def test_get_batch_equals_draw_then_windows():
    data = np.arange(200, dtype=np.uint16)
    rng_one = np.random.default_rng(11)
    rng_two = np.random.default_rng(11)
    x, y, weights = get_batch(data, 16, 4, "cpu", rng_one)
    starts = draw_starts(data, 16, 4, rng_two)
    ex, ey, ew = windows(data, 16, starts, "cpu")

    assert torch.equal(x, ex)
    assert torch.equal(y, ey)
    assert weights is None and ew is None


def test_missing_token_file_is_a_data_error(tmp_path):
    with pytest.raises(DataError):
        load_tokens(tmp_path / "absent.bin")
    assert load_mask(tmp_path / "absent.bin") is None
