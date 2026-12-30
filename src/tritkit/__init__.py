"""Pretrain ternary language models and generate text."""

from __future__ import annotations

from .config import Config, ModelConfig, QualityConfig, TrainConfig
from .data.corpus import DatasetConfig
from .errors import (
    CheckpointError,
    ConfigError,
    DataError,
    ExportError,
    OutOfMemoryError,
    TritkitError,
)
from .generate import Generator, generate
from .presets import PRESETS, Estimate, estimate
from .pretrain import RunResult, pretrain

__version__ = "0.0.5"

__all__ = [
    "CheckpointError",
    "Config",
    "ConfigError",
    "DataError",
    "ExportError",
    "Generator",
    "ModelConfig",
    "QualityConfig",
    "OutOfMemoryError",
    "RunResult",
    "PRESETS",
    "Estimate",
    "estimate",
    "TrainConfig",
    "TritkitError",
    "__version__",
    "DatasetConfig",
    "generate",
    "pretrain",
]
