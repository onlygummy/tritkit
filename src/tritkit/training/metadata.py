"""Shared metadata keys and format version for checkpoints and resume state.

Keeping the keys in one module stops a rename in checkpoint I/O from silently
drifting away from resume diagnostics. Version 1 headers had no version field;
a missing field is still treated as version 1 so older artifacts remain
readable.
"""

from __future__ import annotations

MODEL_CONFIG = "llm.model_config"
TRAIN_CONFIG = "llm.train_config"
TOKENIZER = "llm.tokenizer"
MODE = "llm.mode"
STEP = "llm.step"
VAL_LOSS = "llm.val_loss"
FINGERPRINT = "llm.fingerprint"
QUANTIZED = "llm.quantized"
FORMAT_VERSION = "llm.format_version"
RNG_TRAIN = "llm.rng.train"
RNG_EVAL = "llm.rng.eval"
OPTIMIZER_SCALARS = "llm.optimizer.scalars"
TORCH_RNG = "rng.torch"

CURRENT_FORMAT = "1"


def check_version(meta: dict[str, str]) -> None:
    """Raise ValueError when a header uses a format this build cannot read."""
    raw = meta.get(FORMAT_VERSION)
    if raw is None or str(raw) == CURRENT_FORMAT:
        return
    raise ValueError(
        f"unsupported format version {raw!r}; this build reads "
        f"{CURRENT_FORMAT}"
    )
