"""Masked and chunked cross-entropy for next-token training.

The loss is computed only on tokens the mask marks as targets. When a chunk
size is configured, the custom autograd function keeps the logit matrix out
of peak memory by rebuilding one slice of logits per forward/backward pass;
the objective and gradients match the unchunked path to summation order.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..config import TrainConfig
from .optimize import autocast
from .resources import Plan


def masked_loss(logits, targets, weights, total=None):
    """Cross entropy averaged over the masked tokens.

    With accumulation the batches share one denominator, so the caller passes
    the total weight of every micro-batch.
    """
    flat = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        reduction="none",
    )
    if weights is None:
        return flat.mean()

    weights = weights.reshape(-1)
    if total is None:
        return (flat * weights).sum() / weights.sum().clamp(min=1.0)
    return (flat * weights).sum() / total


class _ChunkedCrossEntropy(torch.autograd.Function):
    """Cross entropy that never holds the whole logit matrix.

    Forward keeps only the hidden state, the weight, the targets and the
    mask; backward rebuilds each slice's logits, forms `softmax - onehot` and
    uses that for both gradients. It is the same objective, so the loss and
    the gradients match the unchunked path to within summation order.
    """

    @staticmethod
    def forward(ctx, hidden, weight, targets, mask, total, chunk):
        rows = hidden.reshape(-1, hidden.size(-1))
        flat_targets = targets.reshape(-1)
        flat_mask = mask.reshape(-1)

        summed = torch.zeros((), dtype=rows.dtype, device=rows.device)
        for start in range(0, flat_targets.numel(), chunk):
            stop = start + chunk
            logits = rows[start:stop] @ weight.t()
            nll = F.cross_entropy(
                logits, flat_targets[start:stop], reduction="none"
            )
            summed = summed + (nll * flat_mask[start:stop]).sum()

        ctx.save_for_backward(rows, weight, flat_targets, flat_mask)
        ctx.total = total
        ctx.chunk = chunk
        ctx.hidden_shape = hidden.shape
        return summed / total

    @staticmethod
    def backward(ctx, grad_output):
        rows, weight, flat_targets, flat_mask = ctx.saved_tensors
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
            probs *= flat_mask[start:stop, None]
            probs *= scale

            grad_rows[start:stop] = probs @ weight
            grad_weight += probs.t() @ slice_rows

        return (
            grad_rows.reshape(ctx.hidden_shape),
            grad_weight,
            None,
            None,
            None,
            None,
        )


def chunked_loss(hidden, weight, targets, mask, total, chunk: int):
    """One slice at a time; `total` is the weight sum of the whole update."""
    return _ChunkedCrossEntropy.apply(
        hidden, weight, targets, mask, total.clamp(min=1.0), chunk
    )


def loss_for(model, x, y, weights, cfg: TrainConfig, plan: Plan, total=None):
    """The masked loss, chunked over tokens when a chunk size is set."""
    if weights is None:
        _, loss = model(x, y)
        return loss
    chunk = cfg.ce_chunk
    if chunk <= 0:
        with autocast(plan):
            logits, _ = model(x)
        return masked_loss(logits.float(), y, weights, total)
    if total is None:
        total = weights.reshape(-1).sum()
    return chunked_loss(
        model.hidden(x), model.lm_head.weight, y, weights, total, chunk
    )
