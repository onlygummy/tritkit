"""Chunked next-token cross entropy with recomputed logits."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..config import TrainConfig
from .optimize import autocast
from .resources import Plan


class _ChunkedCrossEntropy(torch.autograd.Function):
    """Cross entropy that never holds the whole logit matrix.

    Backward reconstructs logits from hidden states and the tied embedding.
    """

    @staticmethod
    def forward(ctx, hidden, weight, targets, chunk):
        rows = hidden.reshape(-1, hidden.size(-1))
        flat_targets = targets.reshape(-1)
        total = flat_targets.numel()

        summed = torch.zeros((), dtype=rows.dtype, device=rows.device)
        for start in range(0, flat_targets.numel(), chunk):
            stop = start + chunk
            logits = rows[start:stop] @ weight.t()
            nll = F.cross_entropy(logits, flat_targets[start:stop], reduction="none")
            summed = summed + nll.sum()

        ctx.save_for_backward(rows, weight, flat_targets)
        ctx.total = total
        ctx.chunk = chunk
        ctx.hidden_shape = hidden.shape
        return summed / total

    @staticmethod
    def backward(ctx, *grad_outputs):
        (grad_output,) = grad_outputs
        rows, weight, flat_targets = ctx.saved_tensors
        grad_rows = torch.zeros_like(rows)
        grad_weight = torch.zeros_like(weight)
        scale = grad_output / ctx.total

        for start in range(0, flat_targets.numel(), ctx.chunk):
            stop = start + ctx.chunk
            slice_rows = rows[start:stop]
            slice_targets = flat_targets[start:stop]

            logits = slice_rows @ weight.t()
            probs = torch.softmax(logits, dim=-1)
            probs[
                torch.arange(slice_targets.size(0), device=probs.device),
                slice_targets,
            ] -= 1.0
            probs *= scale

            grad_rows[start:stop] = probs @ weight
            grad_weight += probs.t() @ slice_rows

        return (
            grad_rows.reshape(ctx.hidden_shape),
            grad_weight,
            None,
            None,
        )


def loss_for(model, x, y, cfg: TrainConfig, plan: Plan):
    """Average over all next-token targets in this microbatch."""
    with autocast(plan):
        if cfg.ce_chunk <= 0 or y.numel() <= cfg.ce_chunk:
            return model(x, y)[1]
        hidden = model.hidden(x)
    # Recompute logits in the same precision during forward and backward.
    with torch.autocast(device_type=x.device.type, enabled=False):
        return _ChunkedCrossEntropy.apply(
            hidden.float(), model.lm_head.weight.float(), y, cfg.ce_chunk
        )
