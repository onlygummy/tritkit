"""One training step, evaluation and memory-pressure adaptation."""

from __future__ import annotations

import gc
import math
import time
from dataclasses import replace

import torch

from ..config import TrainConfig
from ..data import batching
from ..data.batching import draw_starts, windows
from . import resources
from .loss import loss_for
from .optimize import disable_fp16, fp16_fallback, grad_scaler
from .progress import Progress
from .reporting import emit
from .resources import Plan


class MemoryExhausted(RuntimeError):
    """No step size fits, and no amount of waiting will change that."""


class _PrecisionOverflow(RuntimeError):
    """The FP16 scaler skipped an update, or forward loss overflowed."""

    def __init__(self, *, forward: bool = False):
        self.forward = forward


FP16_OVERFLOW_RETRIES = 8


def _out_of_memory(error: Exception) -> bool:
    """torch reports CPU and CUDA exhaustion as a RuntimeError, not OSError."""
    text = str(error).lower()
    return isinstance(error, torch.OutOfMemoryError) or (
        "not enough memory" in text or "out of memory" in text
    )


def give_up_message(plan: Plan) -> str:
    free = (
        resources.available_vram_gb() if plan.use_cuda else resources.available_ram_gb()
    )
    location = "CUDA out of memory" if plan.use_cuda else "machine out of memory"
    details = f" ({free:.2f} GB free/reusable)" if free is not None else ""
    return (
        f"{location} at micro batch {plan.batch_size}{details}. "
        "No smaller step would help."
    )


def _release_memory(plan: Plan) -> None:
    gc.collect()
    if plan.use_cuda:
        try:
            torch.cuda.empty_cache()
        except RuntimeError:
            pass


def train_step(
    model,
    optimizer,
    data,
    model_cfg,
    cfg: TrainConfig,
    plan,
    device,
    rng,
    *,
    progress: Progress | None = None,
) -> tuple[float, Plan]:
    """One optimizer update, shrinking the micro batch if the machine refuses.

    The window starts are drawn once, before any split, and a retry re-cuts
    the same windows. Only the grouping changes, never the data or the
    effective batch.
    """
    if plan.dtype == "fp16" and fp16_fallback(optimizer):
        plan = replace(plan, dtype="fp32")
    starts = draw_starts(
        data, model_cfg.block_size, plan.batch_size * plan.grad_accum, rng
    )
    waited = 0
    overflow_retries = 0
    while True:
        try:
            return (
                attempt(
                    model,
                    optimizer,
                    data,
                    model_cfg,
                    cfg,
                    plan,
                    device,
                    starts,
                ),
                plan,
            )
        except MemoryExhausted:
            # Finalizing an update may already have mutated optimizer state or
            # weights. A smaller retry must never apply a second partial update.
            raise
        except _PrecisionOverflow as error:
            overflow_retries += 1
            if error.forward or overflow_retries >= FP16_OVERFLOW_RETRIES:
                emit(
                    progress,
                    "FP16 forward loss or repeated overflow; retrying in FP32",
                    err=True,
                )
                disable_fp16(optimizer)
                plan = replace(plan, dtype="fp32")
            else:
                emit(progress, "FP16 overflow; retrying at lower loss scale", err=True)
            optimizer.zero_grad(set_to_none=True)
            continue
        except RuntimeError as error:
            if not _out_of_memory(error):
                raise

        # The exception scope has now ended; traceback-held activations can
        # be freed before collecting memory or retrying the forward/backward.
        optimizer.zero_grad(set_to_none=True)
        _release_memory(plan)
        if not plan.use_cuda and resources.machine_is_full():
            waited += 1
            if waited > resources.RAM_WAIT_TRIES:
                raise MemoryExhausted(give_up_message(plan))
            emit(
                progress,
                f"waiting {resources.RAM_WAIT_SECONDS}s for memory "
                f"(attempt {waited}/{resources.RAM_WAIT_TRIES})",
                err=True,
            )
            time.sleep(resources.RAM_WAIT_SECONDS)
            continue

        smaller = resources.shrink_micro_batch(plan)
        if smaller is None:
            raise MemoryExhausted(give_up_message(plan))

        emit(
            progress,
            f"out of memory - micro batch {plan.batch_size} -> "
            f"{smaller.batch_size}, accum {plan.grad_accum} -> "
            f"{smaller.grad_accum} (effective batch unchanged)",
            err=True,
        )
        plan = smaller


def attempt(
    model, optimizer, data, model_cfg, cfg: TrainConfig, plan, device, starts
) -> float:
    """One pass over `starts`, cut into `grad_accum` micro-batches."""
    model.train()
    optimizer.zero_grad(set_to_none=True)

    scaler = grad_scaler(optimizer, plan)
    seen = 0.0
    for i in range(0, len(starts), plan.batch_size):
        batch = starts[i : i + plan.batch_size]
        x, y = windows(data, model_cfg.block_size, batch, device)
        loss = loss_for(model, x, y, cfg, plan) * (len(batch) / len(starts))
        value = loss.item()
        if not math.isfinite(value):
            if scaler is not None:
                # A nonfinite forward loss cannot be fixed by a lower loss scale.
                raise _PrecisionOverflow(forward=True)
            raise FloatingPointError("nonfinite training loss; update not applied")
        if scaler is None:
            loss.backward()
        else:
            scaler.scale(loss).backward()
        seen += value

    # Retrying is safe only while nothing has modified optimizer state. Even
    # a failed step/unscale/clip may leave a partially changed optimizer or
    # scaler; abort instead of applying the same update twice.
    try:
        if scaler is not None:
            scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), cfg.grad_clip, error_if_nonfinite=scaler is None
        )
        if scaler is not None and not torch.isfinite(norm).item():
            # Never step a nonfinite clipped gradient, even if individual
            # gradients were finite but the aggregate norm overflowed.
            scaler.update(new_scale=scaler.get_scale() * scaler.get_backoff_factor())
            raise _PrecisionOverflow()
        if scaler is None:
            optimizer.step()
        else:
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            # GradScaler did not step on overflow. Repeat the same windows
            # without advancing the optimizer/schedule/processed-token count.
            if scaler.get_scale() < scale_before:
                raise _PrecisionOverflow()
    except RuntimeError as error:
        if _out_of_memory(error):
            raise MemoryExhausted(
                "out of memory while finalizing optimizer update; "
                "cannot safely retry because optimizer state may have changed."
            ) from error
        raise
    return seen


def evaluate_starts(model, data, model_cfg, cfg: TrainConfig, plan, device, starts):
    """Token-weighted mean over fixed windows, reducing only the eval slice on OOM."""
    was_training = model.training
    model.eval()
    micro = min(plan.batch_size, len(starts))
    if micro < 1:
        model.train(was_training)
        raise ValueError("evaluation needs at least one window")
    seen = 0
    summed = 0.0
    try:
        with torch.no_grad():
            while seen < len(starts):
                count = min(micro, len(starts) - seen)
                try:
                    value = _eval_loss(
                        model,
                        data,
                        model_cfg,
                        cfg,
                        plan,
                        device,
                        starts[seen : seen + count],
                    )
                except RuntimeError as error:
                    if not _out_of_memory(error):
                        raise
                else:
                    if not math.isfinite(value):
                        if plan.dtype == "fp16":
                            plan = replace(plan, dtype="fp32")
                            continue
                        raise FloatingPointError("nonfinite evaluation loss")
                    summed += value * count
                    seen += count
                    continue
                _release_memory(plan)
                if count <= 1:
                    raise MemoryExhausted(
                        "out of memory evaluating a single context window"
                    )
                micro = max(1, count // 2)
        return summed / seen
    finally:
        model.train(was_training)


def _eval_loss(model, data, model_cfg, cfg, plan, device, starts):
    x, y = windows(data, model_cfg.block_size, starts, device)
    return loss_for(model, x, y, cfg, plan).item()


def evaluate(model, data, model_cfg, cfg: TrainConfig, plan, device, rng) -> float:
    """Evaluate the same held-out windows regardless of runtime microbatch."""
    starts = batching.fixed_eval_starts(
        len(data), model_cfg.block_size, cfg.eval_batches * cfg.effective_batch, rng
    )
    return evaluate_starts(model, data, model_cfg, cfg, plan, device, starts)


def maybe_throttle(
    plan: Plan,
    step: int,
    peak_gb: float,
    cfg: TrainConfig,
    progress: Progress | None = None,
) -> tuple[Plan, float]:
    """Look at memory at every eval boundary and shrink if it is tight."""
    if step % cfg.eval_interval:
        return plan, peak_gb

    seen = resources.process_rss_gb()
    if seen is not None:
        peak_gb = max(peak_gb, seen)

    adjusted = resources.throttle_if_low_vram(plan)
    reason = "vram" if adjusted is not None else "ram"
    if adjusted is None:
        adjusted = resources.throttle_if_low_ram(plan, peak_gb or None)
    if adjusted is None:
        return plan, peak_gb
    resources.apply_torch(adjusted)
    emit(
        progress,
        f"{reason} low - batch {plan.batch_size} -> {adjusted.batch_size}, "
        f"accum {plan.grad_accum} -> {adjusted.grad_accum} "
        "(effective batch unchanged)",
        err=True,
    )
    return adjusted, peak_gb


def report_memory(progress: Progress | None = None) -> None:
    """What one step costs here, measured once, right after the first step."""
    used = resources.process_rss_gb()
    free = resources.available_ram_gb()
    if used is None or free is None:
        return
    need = resources.need_free_gb(used)
    emit(
        progress,
        f"memory {used:.2f} GB in this process | "
        f"shrink below {need:.2f} GB free | {free:.1f} GB free",
    )
