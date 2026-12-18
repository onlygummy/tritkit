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
    """bf16 on GPU, fp32 everywhere else. Cheap to call every step."""
    return torch.autocast(
        "cuda", dtype=torch.bfloat16, enabled=plan.dtype == "bf16"
    )
