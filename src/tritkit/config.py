"""Configuration objects for tritkit.

Settings live in code as frozen dataclasses. There are no module-level
singletons: a caller builds what it needs and passes it to `tritkit.run()`.
Every default is the recommended starting point, and every field can be
overridden in the caller's own code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .data.fields import FieldMapping
from .errors import ConfigError

SUPPORTED_EXPORTS = ("gguf", "onnx")
DEFAULT_TERNARY_GROUP = 128


def normalise_exports(values) -> tuple[str, ...]:
    """Return a validated, duplicate-free tuple of export format names."""
    exports = tuple(values)
    unknown = [name for name in exports if name not in SUPPORTED_EXPORTS]
    if unknown:
        raise ConfigError(
            f"unknown export format(s): {', '.join(unknown)}; "
            f"choose from {', '.join(SUPPORTED_EXPORTS)}"
        )
    if len(set(exports)) != len(exports):
        raise ConfigError(f"export formats repeat: {exports}")
    return exports


@dataclass(frozen=True)
class ModelConfig:
    """Shape of the transformer and its tokenizer vocabulary target.

    `vocab_size` is the target passed to the BPE trainer. The tokenizer that
    results may have a slightly different size on a small corpus, and the
    model is built from that actual tokenizer size.
    """

    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    block_size: int = 256
    dropout: float = 0.1
    vocab_size: int = 4096

    def __post_init__(self) -> None:
        if self.d_model < 1:
            raise ConfigError(f"d_model must be positive, got {self.d_model}")
        if self.n_heads < 1:
            raise ConfigError(f"n_heads must be positive, got {self.n_heads}")
        if self.d_model % self.n_heads:
            raise ConfigError(
                f"d_model ({self.d_model}) must be divisible by n_heads "
                f"({self.n_heads})"
            )
        if self.n_layers < 1:
            raise ConfigError(f"n_layers must be positive, got {self.n_layers}")
        if self.block_size < 2:
            raise ConfigError(
                f"block_size must be at least 2, got {self.block_size}"
            )
        if not 0.0 <= self.dropout < 1.0:
            raise ConfigError(
                f"dropout must be in [0, 1), got {self.dropout}"
            )
        if self.vocab_size < 4:
            raise ConfigError(
                f"vocab_size must be at least 4 (three chat markers plus "
                f"one token), got {self.vocab_size}"
            )


@dataclass(frozen=True)
class TrainConfig:
    """Optimisation, evaluation and quantisation settings.

    `effective_batch` is the invariant. `batch_size` is the micro batch the
    machine can hold; the RAM guard may halve it and double accumulation,
    never the product, so loss curves stay comparable across machines.
    """

    effective_batch: int = 32
    batch_size: int = 32
    lr: float = 3e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 100
    max_steps: int = 10000
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 250
    eval_batches: int = 20
    checkpoint_interval: int = 500
    seed: int = 1337
    # Tokens scored per cross-entropy slice. Zero scores a whole batch at
    # once; the slice keeps the logit matrix out of the step's peak memory.
    ce_chunk: int = 2048
    # A finished or interrupted run leaves a resume state; an equal rerun
    # continues it without asking. Set false to always start from step 0.
    resume: bool = True
    # Draw an animated progress line on stderr when it is a terminal.
    progress: bool = True
    # Train with ternary fake quantization in the loop and store trits.
    quantize: bool = True
    # Values sharing one ternary scale. Must divide the quantised columns and
    # be a power of two for the Walsh-Hadamard rotation.
    ternary_group: int = DEFAULT_TERNARY_GROUP

    def __post_init__(self) -> None:
        if self.effective_batch < 1 or self.batch_size < 1:
            raise ConfigError("batch sizes must be positive")
        if self.effective_batch % self.batch_size:
            raise ConfigError(
                f"effective_batch ({self.effective_batch}) must be a multiple "
                f"of batch_size ({self.batch_size}) so accumulation divides "
                f"evenly"
            )
        if self.lr <= 0:
            raise ConfigError(f"lr must be positive, got {self.lr}")
        if not 0.0 <= self.min_lr_ratio <= 1.0:
            raise ConfigError(
                f"min_lr_ratio must be in [0, 1], got {self.min_lr_ratio}"
            )
        if self.warmup_steps < 0:
            raise ConfigError(
                f"warmup_steps cannot be negative, got {self.warmup_steps}"
            )
        if self.max_steps < 1:
            raise ConfigError(
                f"max_steps must be at least 1, got {self.max_steps}"
            )
        if self.weight_decay < 0:
            raise ConfigError(
                f"weight_decay cannot be negative, got {self.weight_decay}"
            )
        if self.grad_clip <= 0:
            raise ConfigError(
                f"grad_clip must be positive, got {self.grad_clip}"
            )
        if self.eval_interval < 1 or self.eval_batches < 1:
            raise ConfigError("eval_interval and eval_batches must be positive")
        if self.checkpoint_interval < 1:
            raise ConfigError("checkpoint_interval must be positive")
        if self.ce_chunk < 0:
            raise ConfigError(f"ce_chunk cannot be negative, got {self.ce_chunk}")
        if self.ternary_group < 1 or self.ternary_group & (self.ternary_group - 1):
            raise ConfigError(
                f"ternary_group must be a positive power of two, got "
                f"{self.ternary_group}"
            )


@dataclass(frozen=True)
class Config:
    """The complete settings for one `tritkit.run()` call.

    `output` is the directory holding the checkpoint, exports and the
    intermediate token files. `export` lists formats written after training
    and defaults to GGUF; ONNX is available with the optional export extra.
    `fields` renames non-standard input columns to the canonical record
    fields; the default leaves every record shape unchanged.
    """

    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    output: Path = field(default_factory=lambda: Path("runs"))
    export: tuple[str, ...] = ("gguf",)
    fields: FieldMapping = field(default_factory=FieldMapping)

    def __post_init__(self) -> None:
        object.__setattr__(self, "output", Path(self.output))
        object.__setattr__(self, "export", normalise_exports(self.export))
        if not isinstance(self.fields, FieldMapping):
            raise ConfigError(
                f"fields must be a FieldMapping, got "
                f"{type(self.fields).__name__}"
            )
