"""Configuration objects for tritkit.

Settings live in code as frozen dataclasses. There are no module-level
singletons: a caller builds what it needs and passes it to `tritkit.pretrain()`.
Every default is the recommended starting point, and every field can be
overridden in the caller's own code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from .errors import ConfigError

SUPPORTED_EXPORTS = ("ternary",)
DEFAULT_TERNARY_GROUP = 256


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

    Attributes:
        d_model: Transformer hidden width.
        n_heads: Number of attention heads.
        n_layers: Number of transformer blocks.
        block_size: Maximum context length in tokens.
        dropout: Training dropout probability.
        vocab_size: Target byte-BPE vocabulary size.
    """

    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 2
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
            raise ConfigError(f"block_size must be at least 2, got {self.block_size}")
        if not 0.0 <= self.dropout < 1.0:
            raise ConfigError(f"dropout must be in [0, 1), got {self.dropout}")
        if self.vocab_size < 4:
            raise ConfigError(
                f"vocab_size must be at least 4 (three control markers plus "
                f"one token), got {self.vocab_size}"
            )


@dataclass(frozen=True)
class QualityConfig:
    """Bounded validation-driven adaptation; never tunes on the test split.

    Small/short runs deliberately keep their fixed schedule. The training token
    budget is an upper bound when early stopping is enabled and eligible.

    Attributes:
        enabled: Enable adaptive evaluation and LR policy.
        min_steps: Minimum scheduled updates and step threshold for decisions.
        min_eval_windows: Minimum number of fixed validation windows evaluated.
        patience: Number of eligible plateau evaluations per LR reduction.
        min_delta: Required meaningful improvement in validation loss.
        lr_factor: Multiplier applied to the learning-rate schedule.
        max_lr_reductions: Maximum plateau-triggered reductions.
        early_stopping: Stop on a further plateau after the reduction limit.
    """

    enabled: bool = True
    min_steps: int = 100
    min_eval_windows: int = 32
    patience: int = 3
    min_delta: float = 0.005
    lr_factor: float = 0.5
    max_lr_reductions: int = 2
    early_stopping: bool = True

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool or type(self.early_stopping) is not bool:
            raise ConfigError("quality flags must be booleans")
        for value in (self.min_steps, self.min_eval_windows, self.patience):
            if type(value) is not int or value < 1:
                raise ConfigError(
                    "quality min_steps, min_eval_windows and patience must be positive integers"
                )
        if (
            type(self.max_lr_reductions) is not int
            or not 0 <= self.max_lr_reductions <= 10
        ):
            raise ConfigError("quality max_lr_reductions must be an integer in [0, 10]")
        if not 0 <= self.min_delta < float("inf"):
            raise ConfigError("quality min_delta must be finite and nonnegative")
        if not 0.1 <= self.lr_factor < 1:
            raise ConfigError("quality lr_factor must be in [0.1, 1)")


@dataclass(frozen=True)
class TrainConfig:
    """Optimisation, evaluation and quantisation settings.

    `effective_batch` is the invariant. `batch_size` is the micro batch the
    machine can hold; the RAM guard may shrink it and increase accumulation
    without changing their product, so loss curves stay comparable across machines.

    Attributes:
        effective_batch: Number of context windows per optimizer update.
        batch_size: Requested runtime microbatch (must divide effective_batch).
        lr: Initial learning rate.
        min_lr_ratio: Minimum ratio for the regular LR schedule.
        warmup_steps: Maximum warmup updates.
        max_steps: Update limit, derived from tokens by pretrain().
        weight_decay: Optimizer weight decay.
        grad_clip: Gradient norm limit.
        eval_interval: Upper bound on evaluation interval in updates.
        eval_batches: Maximum effective batches of fixed evaluation windows.
        checkpoint_interval: Save recovery state every this many updates.
        seed: Seed for training and sampling.
        sampling: Shuffled nonoverlapping epoch windows or random replacement.
        quality: Validation-driven adaptive quality settings.
        ce_chunk: Cross-entropy token slice size; zero scores the full batch.
        resume: Recover a matching interrupted run when possible.
        progress: Show an animated training progress line on terminals.
        ternary_group: Power-of-two scale group; standard GGUF requires 256.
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
    # Maximum number of effective batches of distinct windows per evaluation,
    # independent of the runtime microbatch size.
    eval_batches: int = 20
    checkpoint_interval: int = 500
    seed: int = 1337
    # Cover all full nonoverlapping windows once per epoch by default.
    # "random" retains the with-replacement sampler for experiments.
    sampling: Literal["epoch", "random"] = "epoch"
    quality: QualityConfig = field(default_factory=QualityConfig)
    # Tokens scored per cross-entropy slice. Zero scores a whole batch at
    # once; the slice keeps the logit matrix out of the step's peak memory.
    ce_chunk: int = 2048
    # An interrupted run leaves a resume state; an equal rerun
    # continues it without asking. Set false to always start from step 0.
    resume: bool = True
    # Draw an animated progress line on stderr when it is a terminal.
    progress: bool = True
    # Values sharing one ternary scale. Must divide the quantised columns and
    # be 256 for standard TQ1_0 export.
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
            raise ConfigError(f"max_steps must be at least 1, got {self.max_steps}")
        if self.weight_decay < 0:
            raise ConfigError(
                f"weight_decay cannot be negative, got {self.weight_decay}"
            )
        if self.grad_clip <= 0:
            raise ConfigError(f"grad_clip must be positive, got {self.grad_clip}")
        if self.eval_interval < 1 or self.eval_batches < 1:
            raise ConfigError("eval_interval and eval_batches must be positive")
        if not isinstance(self.quality, QualityConfig):
            raise ConfigError("quality must be a QualityConfig")
        if self.sampling not in ("epoch", "random"):
            raise ConfigError("sampling must be 'epoch' or 'random'")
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
    """The complete settings for one `tritkit.pretrain()` call.

    `output` is the directory holding the checkpoint, exports and the
    intermediate token files. `export` lists formats written after training
    and defaults to standard ternary GGUF.
    """

    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    output: Path = field(default_factory=lambda: Path("runs"))
    export: tuple[str, ...] = ("ternary",)

    def __post_init__(self) -> None:
        object.__setattr__(self, "output", Path(self.output))
        object.__setattr__(self, "export", normalise_exports(self.export))
