"""Pretrain ternary language models and generate text."""
from __future__ import annotations

from .config import Config, ModelConfig, TrainConfig
from .data.corpus import DatasetConfig
from .data.detect import MODES, Detection
from .data.detect import detect as detect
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
from .pretrain import pretrain
from .run import RunResult
from .run import run as run

__version__ = "0.0.1"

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
    "DatasetConfig",
    "generate",
    "pretrain",
]
