"""Training orchestration: load or start a run, drive steps, save results.

The loop itself lives in `engine`; loss math in `loss`; persistence formats in
`checkpoint`/`resume`; artifact writing in `artifacts`; and all user-facing
strings in `reporting`. This module owns the order of those operations.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import ModelConfig, TrainConfig
from ..data.tokenizer import Tokenizer
from ..errors import CheckpointError, OutOfMemoryError
from ..model import GPT, quantize
from ..utils import format_duration, lr_at, seed_everything
from . import artifacts, engine, reporting, resume
from .checkpoint import load as load_checkpoint
from .checkpoint import metadata as checkpoint_metadata
from .metadata import STEP, VAL_LOSS
from .optimize import make_optimizer
from .progress import Progress
from .resources import Plan


@dataclass(frozen=True)
class Outcome:
    """What a finished training run produced."""

    step: int
    val_loss: float
    params: int
    elapsed: float
    test_loss: float | None = None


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

    continuing = _can_resume(cfg, checkpoint_path, resume_path, fingerprint)
    if cfg.resume and resume_path.exists() and not continuing:
        reason = reporting.resume_reason(
            cfg, checkpoint_path, resume_path, fingerprint, model_cfg, tokenizer
        )
        print(f"cannot resume ({reason}); starting fresh", file=sys.stderr)
        resume.discard(resume_path)
    if not cfg.resume:
        if resume_path.exists():
            print(
                "resume=False; discarding saved state and starting fresh",
                file=sys.stderr,
            )
        resume.discard(resume_path)

    resumed = None
    ckpt = None
    if continuing:
        try:
            ckpt = load_checkpoint(
                checkpoint_path, device, ternary_group=cfg.ternary_group
            )
            model = ckpt.model
            model_cfg = ckpt.model_config
            optimizer = make_optimizer(model, cfg.lr, cfg.weight_decay)
            state = resume.load(
                resume_path,
                model,
                optimizer,
                expect_step=ckpt.step,
                expect_fingerprint=fingerprint,
            )
            if state is None:
                print(
                    "resume state does not match the checkpoint; starting fresh",
                    file=sys.stderr,
                )
                resume.discard(resume_path)
                continuing = False
            else:
                resumed = state
        except (CheckpointError, OSError) as error:
            print(
                f"could not load checkpoint ({error}); starting fresh",
                file=sys.stderr,
            )
            resume.discard(resume_path)
            continuing = False

    if not continuing:
        seed_everything(cfg.seed)
        model = _build(model_cfg, device, cfg.ternary_group)
        optimizer = make_optimizer(model, cfg.lr, cfg.weight_decay)
        best_path.unlink(missing_ok=True)
        resume.discard(resume_path)
        step = 0
        best = artifacts.Best()
        resumed = None
    else:
        assert resumed is not None
        step = resumed.step
        best = artifacts.best_so_far(best_path, checkpoint_path, ckpt)

    # The weights are ternary from the first step, so the loss curve is the
    # curve of the model that will be shipped, not of a float one.
    quantize.set_qat(True)
    rng = np.random.default_rng(cfg.seed)
    # Separate stream: evaluation draws batches too, and mixing that into the
    # training generator would make the training data order depend on how
    # often the model was evaluated.
    eval_rng = np.random.default_rng(cfg.seed + 1)
    if resumed is not None:
        resume.restore_streams(resumed, rng, eval_rng)

    step_tokens = reporting.tokens_per_step(plan, model_cfg)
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

    last_val = float("nan")
    if resumed is None:
        val_loss = engine.evaluate(
            model, val_data, model_cfg, cfg, plan, device, eval_rng
        )
        last_val = val_loss
        reporting.log_eval(0, float("nan"), val_loss, cfg.max_steps)

    progress = Progress(
        cfg.max_steps,
        start_step=step,
        tokens_per_step=step_tokens,
        enabled=cfg.progress,
    )
    peak_gb = 0.0
    current_step = step
    last_train_loss = float("nan")
    try:
        with progress:
            for current_step in range(step + 1, cfg.max_steps + 1):
                plan, peak_gb = engine.maybe_throttle(
                    plan, current_step, peak_gb, cfg, progress
                )

                lr = lr_at(
                    current_step,
                    cfg.lr,
                    cfg.warmup_steps,
                    cfg.max_steps,
                    cfg.min_lr_ratio,
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                train_loss, plan = engine.train_step(
                    model,
                    optimizer,
                    train_data,
                    model_cfg,
                    cfg,
                    plan,
                    device,
                    rng,
                    progress=progress,
                )
                last_train_loss = train_loss
                progress.update(current_step, train_loss, lr)
                if current_step == 1:
                    engine.report_memory(progress)

                if current_step % cfg.eval_interval == 0:
                    val_loss = engine.evaluate(
                        model,
                        val_data,
                        model_cfg,
                        cfg,
                        plan,
                        device,
                        eval_rng,
                    )
                    last_val = val_loss
                    is_best = best.offer(current_step, val_loss)
                    reporting.log_eval(
                        current_step,
                        train_loss,
                        val_loss,
                        cfg.max_steps,
                        progress,
                        best=is_best,
                    )
                    if is_best:
                        artifacts.save(
                            model,
                            model_cfg,
                            tokenizer,
                            cfg,
                            current_step,
                            val_loss,
                            best_path,
                            fingerprint,
                            mode=mode,
                            progress=progress,
                        )
                    if (
                        current_step % cfg.checkpoint_interval == 0
                        and current_step != cfg.max_steps
                    ):
                        artifacts.save(
                            model,
                            model_cfg,
                            tokenizer,
                            cfg,
                            current_step,
                            val_loss,
                            checkpoint_path,
                            fingerprint,
                            mode=mode,
                            progress=progress,
                        )
                        artifacts.save_resume(
                            model,
                            optimizer,
                            rng,
                            eval_rng,
                            current_step,
                            resume_path,
                            fingerprint,
                        )

            if cfg.max_steps % cfg.eval_interval:
                val_loss = engine.evaluate(
                    model,
                    val_data,
                    model_cfg,
                    cfg,
                    plan,
                    device,
                    eval_rng,
                )
                last_val = val_loss
                is_best = best.offer(cfg.max_steps, val_loss)
                reporting.log_eval(
                    cfg.max_steps,
                    last_train_loss,
                    val_loss,
                    cfg.max_steps,
                    progress,
                    best=is_best,
                )
                if is_best:
                    artifacts.save(
                        model,
                        model_cfg,
                        tokenizer,
                        cfg,
                        cfg.max_steps,
                        val_loss,
                        best_path,
                        fingerprint,
                        mode=mode,
                        progress=progress,
                    )
    except KeyboardInterrupt:
        val_loss = _fallback_val(last_val, resumed, checkpoint_path)
        artifacts.save(
            model,
            model_cfg,
            tokenizer,
            cfg,
            current_step,
            val_loss,
            checkpoint_path,
            fingerprint,
            mode=mode,
        )
        artifacts.save_resume(
            model,
            optimizer,
            rng,
            eval_rng,
            current_step,
            resume_path,
            fingerprint,
        )
        print(
            f"interrupted at step {current_step}/{cfg.max_steps} - checkpoint "
            "and resume state saved; rerun the same command to continue",
            file=sys.stderr,
        )
        raise
    except engine.MemoryExhausted as error:
        val_loss = _fallback_val(last_val, resumed, checkpoint_path)
        artifacts.save(
            model,
            model_cfg,
            tokenizer,
            cfg,
            current_step,
            val_loss,
            checkpoint_path,
            fingerprint,
            mode=mode,
        )
        artifacts.save_resume(
            model,
            optimizer,
            rng,
            eval_rng,
            current_step,
            resume_path,
            fingerprint,
        )
        raise OutOfMemoryError(
            f"{error} Step {current_step}/{cfg.max_steps}: checkpoint and "
            "resume state are saved; close other programs and call "
            "tritkit.pretrain() again to resume."
        ) from None

    elapsed = time.perf_counter() - started
    final_step = cfg.max_steps
    final_val = _fallback_val(last_val, resumed, checkpoint_path)
    artifacts.save(
        model,
        model_cfg,
        tokenizer,
        cfg,
        final_step,
        final_val,
        checkpoint_path,
        fingerprint,
        mode=mode,
    )
    resume.discard(resume_path)
    artifacts.promote_best(
        best,
        best_path,
        checkpoint_path,
        final_step,
    )

    print(
        f"done {format_duration(elapsed)} | val {final_val:.4f} | "
        f"checkpoint {checkpoint_path.name}"
    )
    test_loss = None
    if test_data is not None:
        test_loss = engine.evaluate(
            model,
            test_data,
            model_cfg,
            cfg,
            plan,
            device,
            np.random.default_rng(cfg.seed + 2),
        )
        print(f"test loss {test_loss:.4f}")
    return Outcome(
        step=final_step,
        val_loss=final_val,
        params=model.num_params(),
        elapsed=elapsed,
        test_loss=test_loss,
    )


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
