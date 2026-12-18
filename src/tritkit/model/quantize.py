"""Ternary quantization: the storage format and the fake-quant used in training.

Every quantised weight is forced to {-1, 0, +1} with one scale per group of
`group` values, so storage drops to log2(3) = 1.585 bits per weight. Five
trits fit in one byte. Before rounding, each group is rotated by

    R = (1/sqrt(n)) * H_n * S

where H_n is a Walsh-Hadamard matrix and S is a fixed diagonal of +/-1 signs.
The signs matter: a plain Hadamard spreads energy but leaves one dominant
channel able to set the shared scale. The transform is orthogonal, so it is
lossless and reversible.

`quantize_model` packs weights into bytes for the checkpoint.
`fake_quantize` rotates, rounds and unrotates in plain torch for training:
the forward pass sees ternary weights, the backward pass passes straight
through the rounding (straight-through estimator). `QuantLinear` caches the
rounded weight by parameter version, so a weight that has not moved is not
rotated again.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

DEFAULT_TERNARY_GROUP = 128
TRITS_PER_BYTE = 5  # 3**5 = 243, the most that fits in a byte
SIGN_SEED = 20261207

# Set while training. When true, every QuantLinear fake-quantises its weight
# in the forward pass so the model learns to live with the ternary grid.
QAT = False


def set_qat(enabled: bool) -> None:
    """Turn fake quantization on or off for every QuantLinear."""
    global QAT
    QAT = enabled


_signs: dict[int, torch.Tensor] = {}


def signs(n: int) -> torch.Tensor:
    """Fixed +/-1 diagonal for a group of n weights, identical every run."""
    if n not in _signs:
        generator = torch.Generator().manual_seed(SIGN_SEED + n)
        _signs[n] = torch.randint(0, 2, (n,), generator=generator).float() * 2 - 1
    return _signs[n]


def fwht(x: torch.Tensor) -> torch.Tensor:
    """Fast Walsh-Hadamard transform along the last axis, unnormalised."""
    n = x.size(-1)
    if n & (n - 1):
        raise ValueError(f"length {n} is not a power of two")

    y = x
    h = 1
    while h < n:
        y = y.reshape(-1, n // (2 * h), 2, h)
        a, b = y[:, :, 0, :], y[:, :, 1, :]
        y = torch.cat([a + b, a - b], dim=-1)
        h *= 2
    return y.reshape(x.shape)


def rotate(x: torch.Tensor) -> torch.Tensor:
    """Into the stored basis: (1/sqrt(n)) H S x."""
    return fwht(x * signs(x.size(-1)).to(x.device)) / math.sqrt(x.size(-1))


def unrotate(x: torch.Tensor) -> torch.Tensor:
    """Back to the model's basis: (1/sqrt(n)) S H x."""
    return signs(x.size(-1)).to(x.device) * fwht(x) / math.sqrt(x.size(-1))


def _ternary(blocks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Round rotated blocks to {-1, 0, +1}; return (trits, scale per block)."""
    scale = blocks.abs().mean(dim=1, keepdim=True) + 1e-8
    trits = torch.clamp(torch.round(blocks / scale), -1, 1)
    return trits, scale


def fake_quantize(weight: torch.Tensor,
                  group: int = DEFAULT_TERNARY_GROUP) -> torch.Tensor:
    """Forward sees ternary weights, backward passes straight through."""
    rows, cols = weight.shape
    if cols % group:
        # Too narrow to rotate as a group. `quantize_model` skips these too,
        # so the layer trains in fp32 and is saved in fp32.
        return weight

    blocks = rotate(weight.reshape(-1, group))
    trits, scale = _ternary(blocks)
    restored = unrotate((trits * scale).reshape(rows, -1, group)).reshape(rows, cols)
    return weight + (restored - weight).detach()


class QuantLinear(torch.nn.Linear):
    """A Linear that fake-quantises its weight while QAT is enabled.

    The ternary weight is rebuilt only when the parameter changes, not on
    every forward. `fake_quantize` returns `w + (wq - w).detach()`, so the
    gradient with respect to `w` is the identity and a cached `wq` gives the
    same forward value and the same backward value as recomputing it.
    `Tensor._version` rises on every in-place update, including AdamW's, so
    the cache invalidates itself and no caller has to remember.
    """

    _ternary: tuple[int, torch.Tensor] | None = None

    def __init__(self, in_features: int, out_features: int, bias: bool = True,
                 group: int = DEFAULT_TERNARY_GROUP) -> None:
        super().__init__(in_features, out_features, bias=bias)
        self.group = group

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not QAT:
            return F.linear(x, self.weight, self.bias)
        return F.linear(x, self._quantized(), self.bias)

    def _quantized(self) -> torch.Tensor:
        """Ternary weight for the current parameter version, straight-through.

        Outside autograd (evaluation) the rounded value can be returned as it
        is: there is no gradient to route.
        """
        version = self.weight._version
        cached = self._ternary
        if cached is None or cached[0] != version:
            cached = (version, fake_quantize(self.weight, self.group).detach())
            self._ternary = cached
        if not torch.is_grad_enabled():
            return cached[1]
        # Forward sees the rounded value; backward sees an identity.
        return self.weight + (cached[1] - self.weight).detach()


# --- byte packing, used by the checkpoint ----------------------------------


def pack_trits(trits: torch.Tensor) -> np.ndarray:
    """Pack values in {-1, 0, +1} five per byte, base 3."""
    digits = (trits.detach().to("cpu", torch.int64) + 1).reshape(-1).numpy()
    digits = digits.astype(np.uint32)
    pad = (-digits.size) % TRITS_PER_BYTE
    if pad:
        digits = np.concatenate([digits, np.zeros(pad, np.uint32)])

    groups = digits.reshape(-1, TRITS_PER_BYTE)
    packed = np.zeros(groups.shape[0], np.uint32)
    for slot in range(TRITS_PER_BYTE):
        packed += groups[:, slot] * (3 ** slot)
    return packed.astype(np.uint8)


def unpack_trits(packed: np.ndarray, count: int) -> torch.Tensor:
    """Inverse of `pack_trits`; `count` trims the padding that was added."""
    values = packed.astype(np.uint32)
    digits = np.zeros((values.size, TRITS_PER_BYTE), np.uint32)
    for slot in range(TRITS_PER_BYTE):
        digits[:, slot] = (values // (3 ** slot)) % 3
    flat = digits.reshape(-1)[:count]
    return torch.from_numpy(flat.astype(np.int64) - 1).to(torch.int8)


def quantize_tensor(weight: torch.Tensor,
                    group: int = DEFAULT_TERNARY_GROUP):
    """Return (packed bytes, fp16 scales, original shape) for a 2-D weight."""
    if weight.ndim != 2:
        raise ValueError("only 2-D weights are quantized")
    rows, cols = weight.shape
    if cols % group:
        raise ValueError(f"{cols} columns is not a multiple of group {group}")

    blocks = rotate(weight.detach().to(torch.float32).reshape(-1, group))
    trits, scale = _ternary(blocks)

    # numpy has no view of a CUDA tensor. The rotation runs on the device;
    # only the packed result crosses to the host.
    return (
        pack_trits(trits.to("cpu", torch.int8)),
        scale.squeeze(1).to("cpu", torch.float16).numpy(),
        (rows, cols),
    )


def dequantize_tensor(packed, scales, shape,
                      group: int = DEFAULT_TERNARY_GROUP) -> torch.Tensor:
    rows, cols = shape
    trits = unpack_trits(packed, rows * cols).to(torch.float32)
    blocks = trits.reshape(rows, cols // group, group)
    # Keep the scale axis aligned with the group axis: a bare (rows, 1)
    # broadcasts against the last axis and multiplies rows by rows.
    scale = torch.from_numpy(scales.astype(np.float32)).reshape(rows, -1, 1)
    restored = unrotate((blocks * scale).reshape(-1, group))
    return restored.reshape(rows, cols)


@dataclass
class QuantizedModel:
    tensors: dict[str, np.ndarray] = field(default_factory=dict)
    scales: dict[str, np.ndarray] = field(default_factory=dict)
    shapes: dict[str, tuple] = field(default_factory=dict)

    @property
    def packed_bytes(self) -> int:
        return sum(a.nbytes for a in self.tensors.values()) + sum(
            a.nbytes for a in self.scales.values()
        )

    @property
    def weight_count(self) -> int:
        return sum(rows * cols for rows, cols in self.shapes.values())

    @property
    def bits_per_weight(self) -> float:
        return self.packed_bytes * 8 / max(1, self.weight_count)


def quantize_model(model: torch.nn.Module,
                   group: int = DEFAULT_TERNARY_GROUP) -> QuantizedModel:
    """Quantize every QuantLinear weight wide enough for one group."""
    result = QuantizedModel()
    for module_name, module in model.named_modules():
        if not isinstance(module, QuantLinear):
            continue
        if module.weight.size(1) % group:
            continue  # narrower than one group; nothing sensible to rotate
        name = f"{module_name}.weight"
        result.tensors[name], result.scales[name], result.shapes[name] = (
            quantize_tensor(module.weight, group)
        )
    return result
