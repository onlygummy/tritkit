"""Read token arrays and cut random training windows.

The token files are memory-mapped, so a corpus larger than RAM still works.
There is no DataLoader on purpose: on Windows each worker re-imports the
package and holds its own copy of the data, which is a common cause of a
machine running out of memory mid-training.

For masked modes a second array sits beside the tokens: one byte per token,
1 where the loss counts. It travels with the batch so the mask can never
drift out of step with the tokens it describes.

Drawing and slicing are separate calls on purpose. One optimizer update draws
its whole batch of window starts first and only then cuts that list into
micro-batches, so a machine that splits the update into eight small batches
sees exactly the windows a machine that does it in one would see.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..errors import DataError


def load_tokens(path: Path) -> np.memmap:
    """Map the token file opened read-only."""
    path = Path(path)
    if not path.exists():
        raise DataError(f"missing token file {path}")
    return np.memmap(path, dtype=np.uint16, mode="r")


def load_mask(path: Path) -> np.memmap | None:
    """Absent means prose data, where every token carries loss."""
    path = Path(path)
    if not path.exists():
        return None
    return np.memmap(path, dtype=np.uint8, mode="r")


def draw_starts(data: np.memmap, block_size: int, count: int,
                generator: np.random.Generator) -> np.ndarray:
    """`count` window starts, drawn once per optimizer update."""
    max_start = len(data) - block_size - 1
    if max_start <= 0:
        raise DataError(
            f"data has {len(data)} tokens, need at least {block_size + 2}"
        )
    return generator.integers(0, max_start, size=count)


def windows(data: np.memmap, block_size: int, starts: np.ndarray,
            device: str, mask: np.memmap | None = None):
    """Turn window starts into (inputs, targets, loss_mask).

    Targets are inputs shifted by one. The mask is shifted the same way as
    the targets, so a mask entry lines up with the token it governs. torch
    has no uint16 compute path, so windows are widened to int64 on the way in.
    """
    import torch

    if mask is not None and len(mask) != len(data):
        raise DataError(
            f"mask has {len(mask)} entries but the tokens have {len(data)}; "
            "rerun tritkit to rebuild the token files"
        )

    stacked = np.stack([np.asarray(data[s:s + block_size + 1]) for s in starts])
    x = torch.from_numpy(stacked[:, :-1].astype(np.int64))
    y = torch.from_numpy(stacked[:, 1:].astype(np.int64))

    weights = None
    if mask is not None:
        mask_windows = np.stack(
            [np.asarray(mask[s:s + block_size + 1]) for s in starts]
        )
        weights = torch.from_numpy(mask_windows[:, 1:].astype(np.float32))

    return (
        x.to(device),
        y.to(device),
        None if weights is None else weights.to(device),
    )


def get_batch(
    data: np.memmap,
    block_size: int,
    batch_size: int,
    device: str,
    generator: np.random.Generator,
    mask: np.memmap | None = None,
):
    """One batch of `batch_size` windows. Draw, then build."""
    starts = draw_starts(data, block_size, batch_size, generator)
    return windows(data, block_size, starts, device, mask)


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
            parts.append(self.maps[index][start - offset:stop - offset])
            start = self.ends[index]
            index += 1
        return parts[0] if len(parts) == 1 else np.concatenate(parts)
