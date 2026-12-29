"""Checkpoint, best-model and resume-state artifacts written during training.

The write side of persistence lives here; `checkpoint.py` and `resume.py`
own the file formats. Every write goes through an atomic replace so a crash
mid-write cannot destroy a good artifact.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import uuid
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
        if step == 0 or not math.isfinite(val_loss) or val_loss >= self.loss:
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
    model,
    optimizer,
    rng,
    eval_rng,
    step: int,
    resume_path: Path,
    fingerprint: str,
    quality_state: dict | None = None,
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
        quality_state=quality_state,
    )


def _pair_directory(resume_path: Path) -> Path:
    return resume_path.with_name(f".{resume_path.name}.generations")


def has_pair(resume_path: Path) -> bool:
    """A committed generation exists even when its public aliases are missing."""
    return (_pair_directory(resume_path) / "latest.json").is_file()


def _publish_alias(source: Path, target: Path) -> None:
    """Use a hard link if possible; Drive/other filesystems can copy instead."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".publish.tmp")
    try:
        tmp.unlink(missing_ok=True)
        try:
            os.link(source, tmp)
        except OSError:
            shutil.copyfile(source, tmp)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def _publish_generation(
    generation: Path, checkpoint_path: Path, best_path: Path, resume_path: Path
) -> None:
    _publish_alias(generation / "checkpoint.safetensors", checkpoint_path)
    _publish_alias(generation / "resume.safetensors", resume_path)
    best = generation / "best.safetensors"
    if best.exists():
        _publish_alias(best, best_path)
    else:
        best_path.unlink(missing_ok=True)


def _read_generation(resume_path: Path) -> Path:
    """Validate the pointer and headers before modifying any public alias."""
    root = _pair_directory(resume_path)
    try:
        record = json.loads((root / "latest.json").read_text(encoding="utf-8"))
        name = record["generation"]
        if not isinstance(name, str) or re.fullmatch(r"[a-f0-9]{32}", name) is None:
            raise ValueError("invalid generation name")
        generation = root / name
        step, fingerprint = record["step"], record["fingerprint"]
        meta = checkpoint_metadata(generation / "checkpoint.safetensors")
        info = resume.info(generation / "resume.safetensors")
        if (
            int(meta[schema.STEP]) != step
            or meta.get(schema.FINGERPRINT) != fingerprint
            or info is None
            or info.step != step
            or info.fingerprint != fingerprint
        ):
            raise ValueError("checkpoint and optimizer state do not match")
        best = generation / "best.safetensors"
        if best.exists():
            meta = checkpoint_metadata(best)
            if (
                int(meta[schema.STEP]) > step
                or meta.get(schema.FINGERPRINT) != fingerprint
            ):
                raise ValueError("best checkpoint belongs to a different generation")
        return generation
    except (OSError, ValueError, TypeError, KeyError, CheckpointError) as exc:
        raise CheckpointError(
            f"Cannot restore committed checkpoint generation: {exc}"
        ) from exc


def restore_pair(checkpoint_path: Path, best_path: Path, resume_path: Path) -> None:
    """Recover a committed pair even if the previous process died publishing it."""
    if has_pair(resume_path):
        _publish_generation(
            _read_generation(resume_path), checkpoint_path, best_path, resume_path
        )


def save_pair(
    model,
    optimizer,
    model_cfg,
    tokenizer,
    cfg,
    rng,
    eval_rng,
    step: int,
    val_loss: float,
    checkpoint_path: Path,
    best_path: Path,
    resume_path: Path,
    fingerprint: str,
    *,
    mode=None,
    progress=None,
    quality_state: dict | None = None,
) -> None:
    """Stage both files, then atomically commit their unique generation pointer.

    A crash before publishing the pointer leaves the previous pair untouched.
    A crash afterwards can reconstruct the public filenames from the committed
    generation. Keep the matching best-model snapshot, too, so uncommitted
    later evaluations cannot leak into a resumed run.
    """
    root = _pair_directory(resume_path)
    root.mkdir(parents=True, exist_ok=True)
    generation = root / uuid.uuid4().hex
    generation.mkdir()
    save(
        model,
        model_cfg,
        tokenizer,
        cfg,
        step,
        val_loss,
        generation / "checkpoint.safetensors",
        fingerprint,
        mode=mode,
        progress=progress,
    )
    save_resume(
        model,
        optimizer,
        rng,
        eval_rng,
        step,
        generation / "resume.safetensors",
        fingerprint,
        quality_state=quality_state,
    )
    if best_path.exists():
        meta = checkpoint_metadata(best_path)
        if (
            int(meta[schema.STEP]) <= step
            and meta.get(schema.FINGERPRINT) == fingerprint
        ):
            _publish_alias(best_path, generation / "best.safetensors")
    pointer, tmp = root / "latest.json", root / "latest.json.tmp"
    try:
        with tmp.open("w", encoding="utf-8") as file:
            json.dump(
                {
                    "generation": generation.name,
                    "step": step,
                    "fingerprint": fingerprint,
                },
                file,
            )
            file.flush()
            os.fsync(file.fileno())
        os.replace(tmp, pointer)
    finally:
        tmp.unlink(missing_ok=True)
    _publish_generation(generation, checkpoint_path, best_path, resume_path)
    # Once the new generation is visible, unreferenced stage folders are safe
    # to remove. A process killed here only leaves extra disk files.
    for path in root.iterdir():
        if path != generation and re.fullmatch(r"[a-f0-9]{32}", path.name):
            shutil.rmtree(path, ignore_errors=True)


def discard_pair(resume_path: Path) -> None:
    """The exported checkpoint is complete; no training state is needed."""
    root = _pair_directory(resume_path)
    (root / "latest.json").unlink(missing_ok=True)
    resume.discard(resume_path)
    shutil.rmtree(root, ignore_errors=True)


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
    if not copy_atomic(best_path, checkpoint_path):
        raise CheckpointError("Best checkpoint is missing")
    emit(
        progress,
        f"promoted {checkpoint_path.name} <- {best_path.name}  "
        f"step {best.step}  val {best.loss:.4f}",
    )


def best_so_far(best_path: Path, checkpoint_path: Path, ckpt) -> Best:
    """The best validation loss this run has recorded, not the checkpoint's own."""
    loss = ckpt.val_loss
    step = ckpt.step if math.isfinite(loss) else 0
    tracked = False
    if Path(best_path).exists():
        try:
            meta = checkpoint_metadata(best_path)
            candidate = float(meta[schema.VAL_LOSS])
            candidate_step = int(meta[schema.STEP])
            if (
                0 < candidate_step <= ckpt.step
                and math.isfinite(candidate)
                and (not math.isfinite(loss) or candidate <= loss)
            ):
                loss, step = candidate, candidate_step
                tracked = True
        except (CheckpointError, KeyError, ValueError):
            pass
    if not tracked and step and math.isfinite(loss):
        copy_atomic(checkpoint_path, best_path)
    return Best(loss=loss if math.isfinite(loss) else float("inf"), step=step)
