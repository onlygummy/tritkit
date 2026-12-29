"""Read token arrays and cut deterministic training and evaluation windows.

The token files are memory-mapped, so a corpus larger than RAM still works.
There is no DataLoader on purpose: on Windows each worker re-imports the
package and holds its own copy of the data, which is a common cause of a
machine running out of memory mid-training.

Drawing and slicing are separate calls on purpose. One optimizer update draws
its whole batch of window starts first and only then cuts that list into
micro-batches, so a machine that splits the update into eight small batches
sees exactly the windows a machine that does it in one would see.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np

from ..errors import DataError


def load_tokens(path: Path) -> np.memmap:
    """Map the token file opened read-only."""
    path = Path(path)
    if not path.exists():
        raise DataError(f"missing token file {path}")
    return np.memmap(path, dtype=np.uint16, mode="r")


def full_windows(data_length: int, block_size: int) -> int:
    """Complete, disjoint next-token target windows in a token stream."""
    return max(0, (data_length - 1) // block_size)


class EpochSampler:
    """Shuffle full windows once per epoch, independent of runtime batching.

    The seed and total number of windows already processed identify the next
    window exactly. A resumed run reconstructs that position from the number
    of completed optimizer updates rather than serializing a permutation.
    Only the current epoch's permutation is cached. A trailing partial
    window (fewer than `block_size` targets) is excluded.
    """

    def __init__(
        self, data_length: int, block_size: int, seed: int, *, position: int = 0
    ) -> None:
        self.data_length = data_length
        self.block_size = block_size
        self.seed = seed
        self.position = position
        self.count = full_windows(data_length, block_size)
        if not self.count:
            raise DataError(
                f"data has {data_length} tokens, need at least {block_size + 1}"
            )
        if position < 0:
            raise ValueError("sampler position cannot be negative")
        self._epoch = -1
        self._order = np.empty(0, dtype=np.int64)

    def draw(self, count: int) -> np.ndarray:
        starts = np.empty(count, dtype=np.int64)
        written = 0
        while written < count:
            epoch, offset = divmod(self.position, self.count)
            if epoch != self._epoch:
                rng = np.random.default_rng(np.random.SeedSequence([self.seed, epoch]))
                self._order = rng.permutation(self.count)
                self._epoch = epoch
            take = min(count - written, self.count - offset)
            starts[written : written + take] = (
                self._order[offset : offset + take] * self.block_size
            )
            written += take
            self.position += take
        return starts


def fixed_eval_starts(
    data_length: int,
    block_size: int,
    count: int,
    generator: np.random.Generator,
) -> np.ndarray:
    """A fixed, bounded sample of distinct complete evaluation windows.

    Copying the generator means evaluation cannot advance its state, so a
    checkpoint saved later in the run uses the same held-out sample. Different
    seeds (validation and test) can still select different samples.
    """
    available = full_windows(data_length, block_size)
    if not available:
        raise DataError(
            f"data has {data_length} tokens, need at least {block_size + 1}"
        )
    rng = deepcopy(generator)
    selected = rng.choice(available, size=min(count, available), replace=False)
    return selected * block_size


def draw_starts(
    data: np.memmap,
    block_size: int,
    count: int,
    generator: np.random.Generator | EpochSampler,
) -> np.ndarray:
    """`count` window starts, drawn once per optimizer update."""
    if isinstance(generator, EpochSampler):
        if len(data) != generator.data_length or block_size != generator.block_size:
            raise ValueError("epoch sampler does not match the token stream")
        return generator.draw(count)
    max_start = len(data) - block_size - 1
    if max_start <= 0:
        raise DataError(f"data has {len(data)} tokens, need at least {block_size + 2}")
    return generator.integers(0, max_start, size=count)


def windows(data: np.memmap, block_size: int, starts: np.ndarray, device: str):
    """Pair each token with its successor."""
    import torch

    stacked = np.stack([np.asarray(data[s : s + block_size + 1]) for s in starts])
    x = torch.from_numpy(stacked[:, :-1].astype(np.int64))
    y = torch.from_numpy(stacked[:, 1:].astype(np.int64))

    return x.to(device), y.to(device)


def get_batch(
    data: np.memmap,
    block_size: int,
    batch_size: int,
    device: str,
    generator: np.random.Generator,
):
    """One batch of `batch_size` windows. Draw, then build."""
    starts = draw_starts(data, block_size, batch_size, generator)
    return windows(data, block_size, starts, device)


class TokenShards:
    """Expose adjacent memory maps as one stream of contiguous windows."""

    def __init__(self, paths):
        from itertools import accumulate

        self.maps = [load_tokens(path) for path in paths]
        self.ends = list(accumulate(map(len, self.maps)))

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, window: slice):
        from bisect import bisect_right

        start, stop, step = window.indices(len(self))
        if step != 1 or stop <= start:
            raise ValueError("expected a nonempty contiguous window")
        index = bisect_right(self.ends, start)
        parts = []
        while start < stop:
            offset = self.ends[index - 1] if index else 0
            parts.append(self.maps[index][start - offset : stop - offset])
            start = self.ends[index]
            index += 1
        return parts[0] if len(parts) == 1 else np.concatenate(parts)
