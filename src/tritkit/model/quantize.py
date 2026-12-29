"""Direct block ternary QAT and compact checkpoint packing."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from ..config import DEFAULT_TERNARY_GROUP

TRITS_PER_BYTE = 5  # 3**5 = 243, the most that fits in a byte


def set_qat(model: torch.nn.Module, enabled: bool) -> None:
    """Set fake quantization only for the given model (or a single layer).

    Keep QAT independent of the model's training/evaluation mode: validation
    during training must measure the quantized weights, but checkpoint
    inference uses weights that have already been quantized when saved.
    """
    for module in model.modules():
        if isinstance(module, QuantLinear):
            module.set_qat(enabled)


def _ternary(blocks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Round weight blocks to {-1, 0, +1}; return (trits, scale per block)."""
    scale = blocks.abs().mean(dim=1, keepdim=True) + 1e-8
    trits = torch.clamp(torch.round(blocks / scale), -1, 1)
    return trits, scale


def fake_quantize(
    weight: torch.Tensor, group: int = DEFAULT_TERNARY_GROUP
) -> torch.Tensor:
    """Forward sees ternary weights, backward passes straight through."""
    rows, cols = weight.shape
    if cols % group:
        # The row is not aligned to the group size. `quantize_model` skips these too,
        # so the layer trains in fp32 and is saved in fp32.
        return weight

    blocks = weight.float().reshape(-1, group)
    trits, scale = _ternary(blocks)
    restored = (trits * scale.half().float()).reshape_as(weight).to(weight.dtype)
    return weight + (restored - weight).detach()


class QuantLinear(torch.nn.Linear):
    """A Linear that fake-quantises its weight while QAT is enabled.

    The ternary weight is rebuilt only when the parameter changes, not on
    every forward. `fake_quantize` returns `w + (wq - w).detach()`, so the
    gradient with respect to `w` is the identity and a cached `wq` gives the
    same forward value and the same backward value as recomputing it.
    `Tensor._version` rises on every in-place update, including AdamW's, so
    the cache invalidates itself. Parameter replacement and device/dtype
    conversion also invalidate it. Each layer owns its QAT flag and cache.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        group: int = DEFAULT_TERNARY_GROUP,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias)
        self.group = group
        self.qat_enabled = False
        self._ternary: tuple[torch.Tensor, int, torch.Tensor] | None = None

    def set_qat(self, enabled: bool) -> None:
        self.qat_enabled = enabled
        if not enabled:
            self._ternary = None

    def _apply(self, fn, recurse: bool = True):
        # The cache is derived state, not a model parameter or buffer.
        # Release it before .to(), .half(), etc., including device moves.
        self._ternary = None
        return super()._apply(fn, recurse=recurse)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if not self.qat_enabled:
            return F.linear(input, self.weight, self.bias)
        return F.linear(input, self._quantized(), self.bias)

    def _quantized(self) -> torch.Tensor:
        """Ternary weight for the current parameter version, straight-through.

        Outside autograd (evaluation) the rounded value can be returned as it
        is: there is no gradient to route.
        """
        if self.weight.is_inference():
            # Inference tensors do not have a version counter.
            return fake_quantize(self.weight, self.group)
        version = self.weight._version
        cached = self._ternary
        if (
            cached is None
            or cached[0] is not self.weight
            or cached[1] != version
            or cached[2].device != self.weight.device
            or cached[2].dtype != self.weight.dtype
        ):
            with torch.no_grad():
                rounded = fake_quantize(self.weight, self.group).detach()
            cached = (self.weight, version, rounded)
            self._ternary = cached
        if not torch.is_grad_enabled():
            return cached[2]
        # Forward sees the rounded value; backward sees an identity.
        return self.weight + (cached[2] - self.weight).detach()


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
        packed += groups[:, slot] * (3**slot)
    return packed.astype(np.uint8)


def unpack_trits(packed: np.ndarray, count: int) -> torch.Tensor:
    """Inverse of `pack_trits`; `count` trims the padding that was added."""
    values = packed.astype(np.uint32)
    digits = np.zeros((values.size, TRITS_PER_BYTE), np.uint32)
    for slot in range(TRITS_PER_BYTE):
        digits[:, slot] = (values // (3**slot)) % 3
    flat = digits.reshape(-1)[:count]
    return torch.from_numpy(flat.astype(np.int64) - 1).to(torch.int8)


def quantize_tensor(weight: torch.Tensor, group: int = DEFAULT_TERNARY_GROUP):
    """Return (packed bytes, fp16 scales, original shape) for a 2-D weight."""
    if weight.ndim != 2:
        raise ValueError("only 2-D weights are quantized")
    rows, cols = weight.shape
    if cols % group:
        raise ValueError(f"{cols} columns is not a multiple of group {group}")

    blocks = weight.detach().float().reshape(-1, group)
    trits, scale = _ternary(blocks)

    # numpy has no view of a CUDA tensor. The rotation runs on the device;
    # only the packed result crosses to the host.
    return (
        pack_trits(trits.to("cpu", torch.int8)),
        scale.squeeze(1).to("cpu", torch.float16).numpy(),
        (rows, cols),
    )


def dequantize_tensor(
    packed, scales, shape, group: int = DEFAULT_TERNARY_GROUP
) -> torch.Tensor:
    rows, cols = shape
    trits = unpack_trits(packed, rows * cols).to(torch.float32)
    blocks = trits.reshape(rows, cols // group, group)
    # Keep the scale axis aligned with the group axis: a bare (rows, 1)
    # broadcasts against the last axis and multiplies rows by rows.
    scale = torch.from_numpy(scales.astype(np.float32)).reshape(rows, -1, 1)
    return (blocks * scale).reshape(rows, cols)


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


def quantize_model(
    model: torch.nn.Module, group: int = DEFAULT_TERNARY_GROUP
) -> QuantizedModel:
    """Quantize every QuantLinear weight wide enough for one group."""
    result = QuantizedModel()
    for module_name, module in model.named_modules():
        if not isinstance(module, QuantLinear):
            continue
        if module.weight.size(1) % group:
            continue  # row width does not align with the configured group
        name = f"{module_name}.weight"
        result.tensors[name], result.scales[name], result.shapes[name] = (
            quantize_tensor(module.weight, group)
        )
    return result
