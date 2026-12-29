"""Checkpoint, best-model and resume-state artifacts written during training.

The write side of persistence lives here; `checkpoint.py` and `resume.py`
own the file formats. Every write goes through an atomic replace so a crash
mid-write cannot destroy a good artifact.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

from ..config import ModelConfig, TrainConfig
from ..data.tokenizer import Tokenizer
from ..errors import CheckpointError
from . import metadata as schema
from . import resume
from .checkpoint import metadata as checkpoint_metadata
from .checkpoint import save as save_checkpoint
from .progress import Progress
from .reporting import emit


@dataclass
class Best:
    """The lowest validation loss seen so far, and the step that produced it.

    Step 0 is the untrained baseline and never offers itself. NaN never wins
    either: every comparison against NaN is false.
    """

    loss: float = float("inf")
    step: int = 0

    def offer(self, step: int, val_loss: float) -> bool:
        if step == 0 or val_loss != val_loss or val_loss >= self.loss:
            return False
        self.loss, self.step = val_loss, step
        return True


def copy_atomic(source: Path, target: Path) -> bool:
    """Copy `source` over `target` through a temp file and a rename."""
    source, target = Path(source), Path(target)
    if not source.exists():
        return False
    tmp = target.with_name(target.name + ".promote.tmp")
    try:
        shutil.copyfile(source, tmp)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return True


def save(
    model,
    model_cfg: ModelConfig,
    tokenizer: Tokenizer,
    cfg: TrainConfig,
    step: int,
    val_loss: float,
    path: Path,
    fingerprint: str,
    *,
    mode: str | None = None,
    progress: Progress | None = None,
) -> None:
    """Write one checkpoint through the shared atomic saver."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(
        path,
        model,
        model_config=model_cfg,
        train_config=asdict(cfg),
        tokenizer=tokenizer,
        step=step,
        val_loss=val_loss,
        quantized=True,
        ternary_group=cfg.ternary_group,
        fingerprint=fingerprint,
        mode=mode,
    )
    kind = " ternary"
    emit(
        progress,
        f"saved {path.name}{kind}  step {step}  val {val_loss:.4f}",
    )


def save_resume(
    model, optimizer, rng, eval_rng, step: int, resume_path: Path, fingerprint: str
) -> None:
    """Write the state a later process needs to continue this run."""
    resume.save(
        resume_path,
        model,
        optimizer,
        step=step,
        train_rng=rng,
        eval_rng=eval_rng,
        fingerprint=fingerprint,
    )


def promote_best(
    best: Best,
    best_path: Path,
    checkpoint_path: Path,
    final_step: int,
    *,
    progress: Progress | None = None,
) -> None:
    """Make the checkpoint the best step unless the final step already is."""
    if not best.step or best.step == final_step:
        return
    if copy_atomic(best_path, checkpoint_path):
        emit(
            progress,
            f"promoted {checkpoint_path.name} <- {best_path.name}  "
            f"step {best.step}  val {best.loss:.4f}",
        )


def best_so_far(best_path: Path, checkpoint_path: Path, ckpt) -> Best:
    """The best validation loss this run has recorded, not the checkpoint's own."""
    loss, step = ckpt.val_loss, ckpt.step
    tracked = False
    if Path(best_path).exists():
        try:
            meta = checkpoint_metadata(best_path)
            candidate = float(meta[schema.VAL_LOSS])
            if candidate == candidate and (loss != loss or candidate <= loss):
                loss, step = candidate, int(meta[schema.STEP])
                tracked = True
        except (CheckpointError, KeyError, ValueError):
            pass
    if not tracked and loss == loss:
        copy_atomic(checkpoint_path, best_path)
    return Best(loss=loss if loss == loss else float("inf"), step=step)
