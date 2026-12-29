"""Training orchestration: load or start a run, drive steps, save results.

The loop itself lives in `engine`; loss math in `loss`; persistence formats in
`checkpoint`/`resume`; artifact writing in `artifacts`; and all user-facing
strings in `reporting`. This module owns the order of those operations.
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ..config import ModelConfig, TrainConfig
from ..data.batching import EpochSampler
from ..data.tokenizer import Tokenizer
from ..errors import CheckpointError, OutOfMemoryError
from ..model import GPT, quantize
from ..utils import format_duration, lr_at, seed_everything
from . import artifacts, engine, reporting, resume
from .checkpoint import load as load_checkpoint
from .checkpoint import metadata as checkpoint_metadata
from .metadata import STEP, VAL_LOSS
from .metrics import Metrics
from .optimize import fp16_fallback, make_optimizer
from .progress import Progress
from .quality import QualityController
from .resources import Plan


@dataclass(frozen=True)
class Outcome:
    """What a finished training run produced."""

    step: int
    val_loss: float
    params: int
    elapsed: float
    test_loss: float | None = None
    best_step: int = 0
    best_val_loss: float = float("nan")
    final_val_loss: float = float("nan")
    stop_reason: str = "budget_completed"
    quality: dict | None = None

    @property
    def completed_step(self) -> int:
        """Number of successfully completed optimizer updates."""
        return self.step

    @property
    def exported_val_loss(self) -> float:
        """Validation loss measured on the serialized checkpoint itself."""
        return self.val_loss


def fit(
    *,
    model_cfg: ModelConfig,
    cfg: TrainConfig,
    plan: Plan,
    tokenizer: Tokenizer,
    train_data,
    val_data,
    checkpoint_path: Path,
    best_path: Path,
    resume_path: Path,
    fingerprint: str,
    device: str,
    mode: str | None = None,
    test_data=None,
) -> Outcome:
    """Train from scratch or continue a matching run in `resume_path`."""
    started = time.perf_counter()
    checkpoint_path = Path(checkpoint_path)
    best_path = Path(best_path)
    resume_path = Path(resume_path)

    if cfg.resume:
        artifacts.restore_pair(checkpoint_path, best_path, resume_path)
    continuing = _can_resume(cfg, checkpoint_path, resume_path, fingerprint)
    if not continuing and (
        artifacts.has_pair(resume_path)
        or any(path.exists() for path in (checkpoint_path, best_path, resume_path))
    ):
        reason = reporting.resume_reason(
            cfg, checkpoint_path, resume_path, fingerprint, model_cfg, tokenizer
        )
        raise CheckpointError(
            f"Cannot resume ({reason}). Choose a new output directory."
        )

    resumed = None
    ckpt = None
    if continuing:
        ckpt = _load_model_checkpoint(checkpoint_path, device, cfg.ternary_group)
        model = ckpt.model
        optimizer = make_optimizer(model, cfg.lr, cfg.weight_decay)
        resumed = resume.load(
            resume_path,
            model,
            optimizer,
            expect_step=ckpt.step,
            expect_fingerprint=fingerprint,
        )
        if resumed is None:
            raise CheckpointError(
                "Cannot restore master weights or optimizer state. Choose a new output directory."
            )

    if not continuing:
        seed_everything(cfg.seed)
        try:
            model = _build(model_cfg, device, cfg.ternary_group)
        except RuntimeError as error:
            if not engine._out_of_memory(error):
                raise
            raise OutOfMemoryError(
                "Not enough memory to load the model. Choose a smaller model or more memory."
            ) from error
        optimizer = make_optimizer(model, cfg.lr, cfg.weight_decay)
        best_path.unlink(missing_ok=True)
        artifacts.discard_pair(resume_path)
        step = 0
        best = artifacts.Best()
        resumed = None
    else:
        assert resumed is not None
        step = resumed.step
        best = artifacts.best_so_far(best_path, checkpoint_path, ckpt)

    # The weights are ternary from the first step, so the loss curve is the
    # curve of the model that will be shipped, not of a float one.
    quantize.set_qat(model, True)
    if plan.dtype == "fp16" and fp16_fallback(optimizer):
        plan = replace(plan, dtype="fp32")
    rng = np.random.default_rng(cfg.seed)
    # Separate stream: evaluation draws batches too, and mixing that into the
    # training generator would make the training data order depend on how
    # often the model was evaluated.
    eval_rng = np.random.default_rng(cfg.seed + 1)
    if resumed is not None:
        resume.restore_streams(resumed, rng, eval_rng)
    train_sampler = (
        EpochSampler(
            len(train_data),
            model_cfg.block_size,
            cfg.seed,
            position=step * cfg.effective_batch,
        )
        if cfg.sampling == "epoch"
        else rng
    )

    quality = QualityController(
        cfg,
        len(val_data),
        model_cfg.block_size,
        saved=resumed.quality_state if resumed is not None else None,
    )
    if resumed is not None and quality.active and resumed.quality_state is None:
        raise CheckpointError("Cannot resume adaptive training without quality state")
    if quality.state.last_step > step:
        raise CheckpointError("Adaptive quality state is ahead of completed updates")

    step_tokens = reporting.tokens_per_step(plan, model_cfg)
    journal = Metrics(
        checkpoint_path.parent / "metrics.jsonl",
        tokens_per_step=step_tokens,
        resume_step=step if resumed is not None else None,
    )
    journal.record("resume" if resumed is not None else "start", step, plan=plan)
    lines = reporting.startup_lines(
        params=model.num_params(),
        model_cfg=model_cfg,
        train_tokens=len(train_data),
        val_tokens=len(val_data),
        plan=plan,
        cfg=cfg,
        output_dir=checkpoint_path.parent,
        checkpoint_name=checkpoint_path.name,
        resumed_step=None if resumed is None else resumed.step,
    )
    for line in lines:
        print(line)
    print(
        f"quality policy {quality.reason} | {quality.windows:,} fixed validation windows"
    )

    last_val = ckpt.val_loss if ckpt is not None else float("nan")
    last_val_step: int | None = step if last_val == last_val else None
    last_lr: float | None = None
    progress = Progress(
        cfg.max_steps,
        start_step=step,
        tokens_per_step=step_tokens,
        enabled=cfg.progress,
    )
    peak_gb = 0.0
    completed_step = step
    last_train_loss = float("nan")
    updating = False

    def save_pair(
        model, optimizer, step: int, val_loss: float, progress: Progress | None = None
    ):
        # A previous validation belongs to older weights, not this checkpoint.
        # Mark unevaluated checkpoints explicitly instead of promoting them
        # on resume with a stale (possibly baseline) validation score.
        checkpoint_val = val_loss if last_val_step == step else float("nan")
        artifacts.save_pair(
            model,
            optimizer,
            model_cfg,
            tokenizer,
            cfg,
            rng,
            eval_rng,
            step,
            checkpoint_val,
            checkpoint_path,
            best_path,
            resume_path,
            fingerprint,
            mode=mode,
            progress=progress,
            quality_state=quality.snapshot(),
        )
        journal.record(
            "checkpoint",
            step,
            plan=plan,
            val_loss=val_loss if last_val_step == step else None,
            checkpoint_step=step,
        )

    def apply_quality_decision(step: int, loss: float, lr: float | None) -> str | None:
        action = quality.observe(step, loss)
        if action is not None:
            reporting.emit(
                progress,
                f"quality {action}: step {step}, validation loss {loss:.4f}, "
                f"LR multiplier {quality.multiplier:.3f}",
            )
            journal.record(f"quality_{action}", step, plan=plan, val_loss=loss, lr=lr)
        return action

    def validate(model, step: int, train_loss: float, lr: float | None) -> str | None:
        nonlocal last_val, last_val_step
        val_loss = engine.evaluate(
            model, val_data, model_cfg, cfg, plan, device, eval_rng
        )
        last_val = val_loss
        last_val_step = step
        journal.record(
            "validation",
            step,
            plan=plan,
            train_loss=train_loss,
            val_loss=val_loss,
            lr=lr,
        )
        is_best = best.offer(step, val_loss)
        reporting.log_eval(
            step,
            train_loss,
            val_loss,
            cfg.max_steps,
            progress if step else None,
            best=is_best,
        )
        action = apply_quality_decision(step, val_loss, lr)
        if is_best:
            artifacts.save(
                model,
                model_cfg,
                tokenizer,
                cfg,
                step,
                val_loss,
                best_path,
                fingerprint,
                mode=mode,
                progress=progress if step else None,
            )
        return action

    try:
        if resumed is None:
            validate(model, 0, float("nan"), None)
        elif step and step % cfg.eval_interval == 0:
            # A process can be interrupted between the update and its eval.
            # Finish the pending validation before using its next LR.
            if not math.isfinite(last_val):
                validate(model, step, float("nan"), None)
            else:
                apply_quality_decision(step, last_val, None)
        with progress:
            for current_step in range(step + 1, cfg.max_steps + 1):
                if quality.stopped:
                    break
                plan, peak_gb = engine.maybe_throttle(
                    plan, current_step, peak_gb, cfg, progress
                )

                lr = (
                    lr_at(
                        current_step,
                        cfg.lr,
                        cfg.warmup_steps,
                        cfg.max_steps,
                        cfg.min_lr_ratio,
                    )
                    * quality.multiplier
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                updating = True
                train_loss, plan = engine.train_step(
                    model,
                    optimizer,
                    train_data,
                    model_cfg,
                    cfg,
                    plan,
                    device,
                    train_sampler,
                    progress=progress,
                )
                completed_step = current_step
                updating = False
                last_train_loss = train_loss
                last_lr = lr
                progress.update(current_step, train_loss, lr)
                journal.record(
                    "train", completed_step, plan=plan, train_loss=train_loss, lr=lr
                )
                if current_step == 1:
                    engine.report_memory(progress)

                action = None
                if current_step % cfg.eval_interval == 0:
                    action = validate(model, completed_step, train_loss, lr)
                if current_step != cfg.max_steps and (
                    current_step % cfg.checkpoint_interval == 0 or action is not None
                ):
                    save_pair(model, optimizer, completed_step, last_val, progress)

            if completed_step != last_val_step or not math.isfinite(last_val):
                validate(model, completed_step, last_train_loss, last_lr)
    except KeyboardInterrupt:
        if updating or completed_step == 0:
            print(
                "Interrupted before a safe checkpoint. Any previously saved state was preserved.",
                file=sys.stderr,
            )
            raise
        val_loss = _fallback_val(last_val, resumed, checkpoint_path)
        save_pair(model, optimizer, completed_step, val_loss)
        print(
            f"interrupted at step {completed_step}/{cfg.max_steps} - checkpoint "
            "and resume state saved; rerun the same command to continue",
            file=sys.stderr,
        )
        raise
    except engine.MemoryExhausted as error:
        if updating or completed_step == 0:
            raise OutOfMemoryError(
                f"{error} Any previously saved state was preserved."
            ) from error
        val_loss = _fallback_val(last_val, resumed, checkpoint_path)
        save_pair(model, optimizer, completed_step, val_loss)
        raise OutOfMemoryError(
            f"{error} Step {completed_step}/{cfg.max_steps}: checkpoint and "
            "resume state are saved; close other programs and call "
            "tritkit.pretrain() again to resume."
        ) from None

    stop_reason = "validation_plateau" if quality.stopped else "budget_completed"
    if quality.stopped:
        print(f"quality early stop: {completed_step}/{cfg.max_steps} completed updates")
    elapsed = time.perf_counter() - started
    final_step = completed_step
    final_val = _fallback_val(last_val, resumed, checkpoint_path)
    # Commit the final optimizer state before selecting the best artifact.
    # An interrupted final evaluation can then recover this generation.
    save_pair(model, optimizer, final_step, final_val)
    artifacts.promote_best(best, best_path, checkpoint_path, final_step)
    selected_step = best.step or final_step
    selected_val = best.loss if best.step else final_val

    params = model.num_params()
    # Evaluate the quantized artifact and its serialized embedding rather
    # than the float master weights from the final optimizer step. Recreate
    # the validation stream from its original seed; resource-aware slicing
    # must not change the held-out windows.
    del model, optimizer, ckpt
    selected = _load_model_checkpoint(checkpoint_path, device, cfg.ternary_group)
    try:
        exported_val = engine.evaluate(
            selected.model,
            val_data,
            model_cfg,
            cfg,
            plan,
            device,
            np.random.default_rng(cfg.seed + 1),
        )
        test_loss = None
        if test_data is not None:
            test_loss = engine.evaluate(
                selected.model,
                test_data,
                model_cfg,
                cfg,
                plan,
                device,
                np.random.default_rng(cfg.seed + 2),
            )
            print(f"test loss {test_loss:.4f}")
    except engine.MemoryExhausted as error:
        raise OutOfMemoryError(
            f"{error} The completed training state was preserved; rerun to finish evaluation."
        ) from error
    journal.record(
        "checkpoint",
        final_step,
        plan=plan,
        val_loss=exported_val,
        checkpoint_step=selected_step,
    )
    if test_loss is not None:
        journal.record(
            "test",
            final_step,
            plan=plan,
            val_loss=exported_val,
            test_loss=test_loss,
            checkpoint_step=selected_step,
        )
    print(
        f"done {format_duration(elapsed)} | final val {final_val:.4f} | "
        f"checkpoint {checkpoint_path.name} step {selected_step} "
        f"selection val {selected_val:.4f} exported val {exported_val:.4f}"
    )
    artifacts.discard_pair(resume_path)
    return Outcome(
        step=final_step,
        val_loss=exported_val,
        params=params,
        elapsed=elapsed,
        test_loss=test_loss,
        best_step=selected_step,
        best_val_loss=selected_val,
        final_val_loss=final_val,
        stop_reason=stop_reason,
        quality=quality.report(),
    )


def _load_model_checkpoint(path: Path, device: str, ternary_group: int):
    try:
        return load_checkpoint(path, device, ternary_group=ternary_group)
    except RuntimeError as error:
        if not engine._out_of_memory(error):
            raise
        raise OutOfMemoryError(
            "Not enough memory to load the checkpoint. Free memory and rerun."
        ) from error


def _can_resume(
    cfg: TrainConfig, checkpoint_path: Path, resume_path: Path, fingerprint: str
) -> bool:
    if not cfg.resume:
        return False
    meta = resume.info(resume_path)
    if meta is None or not checkpoint_path.exists():
        return False
    if meta.fingerprint != fingerprint:
        return False
    try:
        ckpt_step = int(checkpoint_metadata(checkpoint_path)[STEP])
    except (CheckpointError, KeyError, ValueError):
        return False
    return ckpt_step == meta.step


def _fallback_val(last_val: float, resumed, checkpoint_path: Path) -> float:
    """A resumed run interrupted before its next eval has no fresh val."""
    if last_val == last_val or resumed is None:
        return last_val
    try:
        return float(checkpoint_metadata(checkpoint_path)[VAL_LOSS])
    except (CheckpointError, KeyError, ValueError):
        return last_val


def _build(model_cfg: ModelConfig, device, ternary_group: int) -> GPT:
    """Keep parameters in fp32; bf16 is compute only, applied via autocast."""
    return GPT(model_cfg, ternary_group=ternary_group).to(device)
