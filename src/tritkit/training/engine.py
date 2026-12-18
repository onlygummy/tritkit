"""One training step, evaluation and memory-pressure adaptation."""

from __future__ import annotations

import gc
import time
from dataclasses import replace

import torch

from ..config import TrainConfig
from ..data.batching import draw_starts, get_batch, windows
from . import resources
from .loss import loss_for
from .optimize import autocast
from .progress import Progress
from .reporting import emit
from .resources import Plan


class MemoryExhausted(RuntimeError):
    """No step size fits, and no amount of waiting will change that."""


def _out_of_memory(error: Exception) -> bool:
    """torch reports CPU and CUDA exhaustion as a RuntimeError, not OSError."""
    text = str(error).lower()
    return "not enough memory" in text or "out of memory" in text


def give_up_message(plan: Plan) -> str:
    free = resources.available_ram_gb()
    if free is not None:
        return (
            f"machine out of memory at micro batch {plan.batch_size} "
            f"({free:.2f} GB free). No smaller step would help."
        )
    return (
        f"machine out of memory at micro batch {plan.batch_size}. "
        "No smaller step would help."
    )


def train_step(model, optimizer, data, model_cfg, cfg: TrainConfig, plan,
               device, rng, mask=None, *,
               progress: Progress | None = None) -> tuple[float, Plan]:
    """One optimizer update, shrinking the micro batch if the machine refuses.

    The window starts are drawn once, before any split, and a retry re-cuts
    the same windows. Only the grouping changes, never the data or the
    effective batch.
    """
    starts = draw_starts(
        data, model_cfg.block_size, plan.batch_size * plan.grad_accum, rng
    )
    waited = 0
    while True:
        try:
            return (
                attempt(
                    model, optimizer, data, model_cfg, cfg, plan, device,
                    starts, mask,
                ),
                plan,
            )
        except RuntimeError as error:
            if not _out_of_memory(error):
                raise

            if resources.machine_is_full():
                # Nothing left for anything: the step is not the problem, and
                # one sequence would not fit either. Wait for whatever holds
                # the memory to release it.
                waited += 1
                if waited > resources.RAM_WAIT_TRIES:
                    raise MemoryExhausted(give_up_message(plan)) from None
                emit(
                    progress,
                    f"waiting {resources.RAM_WAIT_SECONDS}s for memory "
                    f"(attempt {waited}/{resources.RAM_WAIT_TRIES})",
                    err=True,
                )
                time.sleep(resources.RAM_WAIT_SECONDS)
                optimizer.zero_grad(set_to_none=True)
                gc.collect()
                continue

            if plan.batch_size == 1:
                raise MemoryExhausted(give_up_message(plan)) from None

            smaller = replace(
                plan,
                batch_size=plan.batch_size // 2,
                grad_accum=plan.grad_accum * 2,
            )
            emit(
                progress,
                f"out of memory - micro batch {plan.batch_size} -> "
                f"{smaller.batch_size}, accum {plan.grad_accum} -> "
                f"{smaller.grad_accum} (effective batch unchanged)",
                err=True,
            )
            plan = smaller
            optimizer.zero_grad(set_to_none=True)
            gc.collect()


def attempt(model, optimizer, data, model_cfg, cfg: TrainConfig, plan,
            device, starts, mask=None) -> float:
    """One pass over `starts`, cut into `grad_accum` micro-batches."""
    model.train()
    optimizer.zero_grad(set_to_none=True)

    batches = [
        windows(
            data, model_cfg.block_size,
            starts[i:i + plan.batch_size], device, mask,
        )
        for i in range(0, len(starts), plan.batch_size)
    ]
    total = None
    if mask is not None:
        total = sum(weights.reshape(-1).sum() for _, _, weights in batches)
        total = total.clamp(min=1.0)

    seen = 0.0
    for x, y, weights in batches:
        with autocast(plan):
            loss = loss_for(model, x, y, weights, cfg, plan, total)
        if mask is None:
            loss = loss / plan.grad_accum
        loss.backward()
        seen += loss.item()

    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
    optimizer.step()
    return seen


def evaluate(model, data, model_cfg, cfg: TrainConfig, plan, device, rng,
             mask=None) -> float:
    """Validation loss. Never touches the training RNG or the model state."""
    was_training = model.training
    model.eval()
    losses = []
    with torch.no_grad():
        for _ in range(cfg.eval_batches):
            x, y, weights = get_batch(
                data, model_cfg.block_size, plan.batch_size, device, rng, mask
            )
            loss = loss_for(model, x, y, weights, cfg, plan)
            losses.append(loss.item())
    model.train(was_training)
    return float(sum(losses) / len(losses))


def maybe_throttle(plan: Plan, step: int, peak_gb: float,
                   cfg: TrainConfig,
                   progress: Progress | None = None) -> tuple[Plan, float]:
    """Look at memory at every eval boundary and shrink if it is tight."""
    if step % cfg.eval_interval:
        return plan, peak_gb

    seen = resources.process_rss_gb()
    if seen is not None:
        peak_gb = max(peak_gb, seen)

    adjusted = resources.throttle_if_low_ram(plan, peak_gb or None)
    if adjusted is None:
        return plan, peak_gb
    resources.apply_torch(adjusted)
    emit(
        progress,
        f"ram low - batch {plan.batch_size} -> {adjusted.batch_size}, "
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
