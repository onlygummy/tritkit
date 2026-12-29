"""Optimizer construction and compute precision policy."""

from __future__ import annotations

import torch

from .resources import Plan


def make_optimizer(model, lr: float, weight_decay: float):
    """AdamW with weight decay on matmul weights only.

    LayerNorm and biases are single vectors; shrinking them toward zero is
    not a regulariser, it is damage.
    """
    decay, no_decay = [], []
    for _, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (decay if param.ndim >= 2 else no_decay).append(param)

    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))


def autocast(plan: Plan):
    """Mixed precision on CUDA; fp32 on CPU and unsupported CUDA devices."""
    dtype = torch.float16 if plan.dtype == "fp16" else torch.bfloat16
    return torch.autocast(
        "cuda", dtype=dtype, enabled=plan.use_cuda and plan.dtype in ("bf16", "fp16")
    )


def grad_scaler(optimizer, plan: Plan):
    """One CUDA FP16 scaler per optimizer, not a process-global setting."""
    if not plan.use_cuda or plan.dtype != "fp16":
        return None
    scaler = getattr(optimizer, "_tritkit_scaler", None)
    if scaler is None:
        scaler = torch.amp.GradScaler("cuda")
        state = getattr(optimizer, "_tritkit_scaler_state", None)
        if state is not None:
            scaler.load_state_dict(state)
        optimizer._tritkit_scaler = scaler
        optimizer._tritkit_scaler_state = None
    return scaler


def fp16_fallback(optimizer) -> bool:
    return bool(getattr(optimizer, "_tritkit_fp16_fallback", False))


def disable_fp16(optimizer) -> None:
    optimizer._tritkit_fp16_fallback = True


def scaler_state(optimizer) -> dict | None:
    scaler = getattr(optimizer, "_tritkit_scaler", None)
    state = (
        scaler.state_dict()
        if scaler is not None
        else getattr(optimizer, "_tritkit_scaler_state", None)
    )
    if state is None and not fp16_fallback(optimizer):
        return None
    state = dict(state or {})
    state["tritkit_fp16_fallback"] = fp16_fallback(optimizer)
    return state


def restore_scaler_state(optimizer, state: dict | None) -> None:
    """Restore lazily so checkpoint loading need not initialize CUDA."""
    state = dict(state or {})
    optimizer._tritkit_fp16_fallback = state.pop("tritkit_fp16_fallback", False)
    scaler = getattr(optimizer, "_tritkit_scaler", None)
    if scaler is not None and state:
        scaler.load_state_dict(state)
    else:
        optimizer._tritkit_scaler_state = state or None
