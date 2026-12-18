"""tritkit: train small ternary language models from your own records.

The whole public surface lives here. A typical call is:

    >>> import tritkit
    >>> result = tritkit.run("data/train.jsonl")
    >>> print(result.checkpoint)
    >>> print(tritkit.generate(result.checkpoint, "What is two plus two?"))

Input records are JSONL or Parquet; `tritkit.detect()` reports which modes a
corpus supports, and `tritkit.run()` selects a supported mode automatically.
Embedding training is not part of this library.
"""

from __future__ import annotations

from .config import Config, ModelConfig, TrainConfig
from .data.detect import MODES, Detection, detect
from .data.fields import FieldMapping
from .errors import (
    CheckpointError,
    ConfigError,
    DataError,
    DetectionError,
    ExportError,
    OutOfMemoryError,
    TritkitError,
)
from .generate import Generator, generate
from .run import RunResult, run

__version__ = "0.1.0"

__all__ = [
    "CheckpointError",
    "Config",
    "ConfigError",
    "DataError",
    "Detection",
    "DetectionError",
    "ExportError",
    "FieldMapping",
    "Generator",
    "MODES",
    "ModelConfig",
    "OutOfMemoryError",
    "RunResult",
    "TrainConfig",
    "TritkitError",
    "__version__",
    "detect",
    "generate",
    "run",
]
