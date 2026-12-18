"""The whole transformer, in one file.

Reading order is the same as the forward pass: rotation, attention,
feed-forward, block, then the model that stacks them. Pre-norm residuals,
rotary positions and weight tying are what every modern decoder-only model
does, so what you learn here transfers.

Positions are rotary: a token's position is a rotation of its queries and
keys, not a table lookup.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ModelConfig
from .quantize import DEFAULT_TERNARY_GROUP, QuantLinear

ROPE_BASE = 10000.0


class Rotary(nn.Module):
    """Rotary position embedding, precomputed up to `max_len`."""

    def __init__(self, head_dim: int, max_len: int,
                 base: float = ROPE_BASE) -> None:
        super().__init__()
        angles = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        positions = torch.arange(max_len).float()
        freqs = torch.outer(positions, angles)  # (T, head_dim / 2)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Rotate (B, H, T, head_dim) using positions starting at zero."""
        seq_len = x.size(-2)
        if seq_len > self.cos.size(0):
            raise ValueError(
                f"sequence length {seq_len} exceeds the rotary table "
                f"({self.cos.size(0)})"
            )
        cos = self.cos[:seq_len].view(1, 1, seq_len, -1)
        sin = self.sin[:seq_len].view(1, 1, seq_len, -1)
        even, odd = x[..., 0::2], x[..., 1::2]
        rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos),
                              dim=-1)
        return rotated.flatten(-2)


class CausalSelfAttention(nn.Module):
    """Tokens look backwards only, so the model cannot read the future."""

    def __init__(self, cfg: ModelConfig,
                 group: int = DEFAULT_TERNARY_GROUP) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        # One projection for q, k and v: three smaller matmuls become one.
        self.qkv = QuantLinear(cfg.d_model, 3 * cfg.d_model, bias=False,
                               group=group)
        self.proj = QuantLinear(cfg.d_model, cfg.d_model, bias=False,
                                group=group)
        self.dropout = nn.Dropout(cfg.dropout)
        self.rotary = Rotary(self.head_dim, cfg.block_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, d_model = x.shape
        qkv = self.qkv(x).reshape(
            batch, seq_len, 3, self.n_heads, self.head_dim
        )
        q, k, v = (t.transpose(1, 2) for t in qkv.unbind(dim=2))

        q = self.rotary(q)
        k = self.rotary(k)

        dropout = self.dropout.p if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=dropout, is_causal=True
        )
        out = out.transpose(1, 2).reshape(batch, seq_len, d_model)
        return self.proj(out)


class FeedForward(nn.Module):
    """Where the model stores what it learned; attention only routes it."""

    def __init__(self, cfg: ModelConfig,
                 group: int = DEFAULT_TERNARY_GROUP) -> None:
        super().__init__()
        self.net = nn.Sequential(
            QuantLinear(cfg.d_model, 4 * cfg.d_model, group=group),
            nn.GELU(),
            QuantLinear(4 * cfg.d_model, cfg.d_model, group=group),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Block(nn.Module):
    """Pre-norm residual: normalise the input, add the result to the stream."""

    def __init__(self, cfg: ModelConfig,
                 group: int = DEFAULT_TERNARY_GROUP) -> None:
        super().__init__()
        self.attn = CausalSelfAttention(cfg, group)
        self.ff = FeedForward(cfg, group)
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.ln2 = nn.LayerNorm(cfg.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.ff(self.ln2(x))


class GPT(nn.Module):
    """The causal language model, one stack of blocks and a tied head."""

    def __init__(self, cfg: ModelConfig,
                 ternary_group: int = DEFAULT_TERNARY_GROUP) -> None:
        super().__init__()
        self.cfg = cfg
        self.ternary_group = ternary_group
        self.wte = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(
            [Block(cfg, ternary_group) for _ in range(cfg.n_layers)]
        )
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        # Weight tying: the input embedding and the output projection are the
        # same matrix, so the model saves vocab*d parameters for free.
        self.lm_head.weight = self.wte.weight

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def hidden(self, idx: torch.Tensor) -> torch.Tensor:
        """The final hidden state, before the output projection."""
        if idx.size(1) > self.cfg.block_size:
            raise ValueError(
                f"sequence length {idx.size(1)} exceeds block_size "
                f"{self.cfg.block_size}"
            )
        x = self.wte(idx)
        for block in self.blocks:
            x = block(x)
        return self.ln_f(x)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run a full sequence and return `(logits, loss)`."""
        x = self.hidden(idx)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1)
            )
        return logits, loss
