"""User-facing log lines and report formatting.

This module imports no torch at module load: `run.py` can use it for data
reports while `import tritkit` still stays free of torch. Resume diagnostics
import the torch-backed persistence modules lazily inside the function.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

from ..config import ModelConfig, TrainConfig
from ..data.records import MIN_ANSWER_CHARS, MIN_TEXT_CHARS
from ..data.tokenizer import Tokenizer
from ..errors import CheckpointError
from . import metadata as schema
from .progress import Progress
from .resources import Plan


def emit(progress: Progress | None, text: str, *, err: bool = False) -> None:
    """Print a permanent line without colliding with the progress line."""
    stream = sys.stderr if err else sys.stdout
    if progress is None:
        print(text, file=stream)
        return
    with progress.paused():
        print(text, file=stream)


def num(value: float) -> str:
    """NaN means "not measured yet", not a number to print."""
    return "--" if value != value else f"{value:.4f}"


def log_eval(step: int, train_loss: float, val_loss: float,
             max_steps: int | None = None, progress: Progress | None = None,
             *, best: bool = False) -> None:
    label = f"{step}/{max_steps}" if max_steps is not None else str(step)
    marker = "  * best" if best else ""
    emit(
        progress,
        f"step {label:>8} | train {num(train_loss)} | "
        f"val {val_loss:.4f}{marker}",
    )


def dropped_details(dropped: dict[str, int], mode: str) -> list[str]:
    """Human-readable reasons for the records that were dropped."""
    details: list[str] = []
    if dropped.get("empty"):
        details.append(f"{dropped['empty']} empty")
    if dropped.get("short"):
        if mode == "pretraining":
            details.append(
                f"{dropped['short']} short (< {MIN_TEXT_CHARS} chars)"
            )
        else:
            details.append(
                f"{dropped['short']} short answers "
                f"(< {MIN_ANSWER_CHARS} chars)"
            )
    if dropped.get("duplicate"):
        details.append(f"{dropped['duplicate']} duplicate")
    return details


def tokens_per_step(plan: Plan, model_cfg: ModelConfig) -> int:
    """Tokens consumed by one optimizer update, accumulation included."""
    return plan.batch_size * plan.grad_accum * model_cfg.block_size


def startup_lines(
    *,
    params: int,
    model_cfg: ModelConfig,
    train_tokens: int,
    val_tokens: int,
    plan: Plan,
    cfg: TrainConfig,
    output_dir: Path,
    checkpoint_name: str,
    resumed_step: int | None,
) -> list[str]:
    """The compact run summary printed before training starts."""
    step_tokens = tokens_per_step(plan, model_cfg)
    epochs = cfg.max_steps * step_tokens / max(1, train_tokens)
    dtype = "bf16" if plan.dtype == "bf16" else "fp32"
    lines = [
        f"model {params:,} parameters | "
        f"{model_cfg.n_layers} layers x {model_cfg.d_model} | "
        f"block {model_cfg.block_size}",
        f"data train {train_tokens:,} tokens | val {val_tokens:,} tokens",
        f"compute {plan.device} | {plan.threads} threads | {dtype} | "
        f"batch {plan.batch_size * plan.grad_accum} "
        f"({plan.batch_size} x {plan.grad_accum}) | "
        f"{step_tokens:,} tokens/step",
        f"schedule {cfg.max_steps:,} steps (~{epochs:.1f} epochs) | "
        f"eval every {cfg.eval_interval} | "
        f"checkpoint every {cfg.checkpoint_interval}",
        f"output {output_dir}",
    ]
    if resumed_step is not None:
        lines.append(
            f"resumed at step {resumed_step}/{cfg.max_steps} from "
            f"{checkpoint_name} (resume=False starts over)"
        )
    return lines


def _meta_json(meta: dict[str, str], key: str):
    raw = meta.get(key)
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return None


def _changed_fields(current: dict, old: dict | None,
                    prefix: str = "") -> list[str]:
    if not isinstance(old, dict):
        return []
    changes: list[str] = []
    for key in sorted(set(current) | set(old)):
        if key not in current or key not in old:
            continue
        if current[key] != old[key]:
            changes.append(f"{prefix}{key} {old[key]!r} -> {current[key]!r}")
    return changes


def resume_reason(cfg: TrainConfig, checkpoint_path: Path, resume_path: Path,
                  fingerprint: str, model_cfg: ModelConfig,
                  tokenizer: Tokenizer) -> str:
    """Name the likely reason a saved run cannot be continued."""
    # Lazy import: persistence modules are torch-backed and this function is
    # only reached when a mismatch has to be explained.
    from . import checkpoint, resume

    info = resume.info(resume_path)
    if info is None:
        return "resume state is unreadable"
    if not checkpoint_path.exists():
        return "checkpoint is missing"

    if info.fingerprint != fingerprint:
        try:
            meta = checkpoint.metadata(checkpoint_path)
        except CheckpointError:
            return "configuration or data changed"
        train_now = asdict(cfg)
        train_now.pop("progress", None)
        train_old = _meta_json(meta, schema.TRAIN_CONFIG)
        if isinstance(train_old, dict):
            train_old.pop("progress", None)
        changes = _changed_fields(train_now, train_old)
        model_old = _meta_json(meta, schema.MODEL_CONFIG)
        changes.extend(_changed_fields(asdict(model_cfg), model_old))
        tokenizer_old = _meta_json(meta, schema.TOKENIZER)
        if tokenizer_old is not None and tokenizer_old != tokenizer.to_dict():
            changes.append("tokenizer changed")
        if changes:
            note = (
                "; the learning-rate schedule depends on max_steps"
                if any(change.startswith("max_steps ") for change in changes)
                else ""
            )
            return "settings changed: " + ", ".join(changes) + note
        return "training data or mode changed"

    try:
        ckpt_step = int(checkpoint.metadata(checkpoint_path)[schema.STEP])
    except (CheckpointError, KeyError, ValueError):
        return "checkpoint header is unreadable"
    if ckpt_step != info.step:
        return (
            f"resume state is at step {info.step} but the checkpoint is at "
            f"step {ckpt_step}"
        )
    return "resume state does not match this run"
