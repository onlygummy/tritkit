"""Small helpers shared by the library."""

from __future__ import annotations

import math
import random


def seed_everything(seed: int) -> None:
    """Make a run repeatable: python, numpy and torch all take the seed."""
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def lr_at(step: int, base_lr: float, warmup: int, max_steps: int,
          min_ratio: float) -> float:
    """Linear warmup, then cosine decay down to `min_ratio * base_lr`.

    Warmup matters because AdamW's second-moment estimate is unreliable for
    the first updates; a full-size step there can wreck the weights.
    """
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    if step >= max_steps:
        return base_lr * min_ratio

    progress = (step - warmup) / max(1, max_steps - warmup)
    cosine = 0.5 * (1.0 + math.cos(progress * math.pi))
    return base_lr * (min_ratio + (1 - min_ratio) * cosine)


def format_duration(seconds: float) -> str:
    """Format seconds as ``MM:SS`` or ``H:MM:SS``."""
    seconds = int(seconds)
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"
