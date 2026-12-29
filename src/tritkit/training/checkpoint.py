"""Checkpoint I/O built on safetensors.

Why not `torch.save`: a `.pt` file is a pickle, so loading one can execute
arbitrary code from the file. safetensors stores a JSON header plus raw
tensor bytes and nothing executable, and it can be memory-mapped.

`wte.weight` and `lm_head.weight` are tied to the same storage. The header
records the model config, tokenizer, step and validation loss, so the file is
self-contained and needs nothing else to reload the model.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_model as _load_weights
from safetensors.torch import save_file
from safetensors.torch import save_model as _save_weights

from ..config import ModelConfig
from ..data.tokenizer import BPETokenizer, Tokenizer
from ..errors import CheckpointError
from ..model import GPT, quantize
from ..model.quantize import DEFAULT_TERNARY_GROUP
from . import metadata as schema

# Suffixes for a packed ternary weight: five trits per byte plus one fp16
# scale per group.
_TRITS = "::trits"
_SCALES = "::scales"


@dataclass
class Checkpoint:
    model: GPT
    model_config: ModelConfig
    tokenizer: Tokenizer
    step: int
    val_loss: float
    mode: str | None = None


def save(
    path: Path,
    model: GPT,
    *,
    model_config: ModelConfig,
    train_config: dict,
    tokenizer: Tokenizer,
    step: int,
    val_loss: float,
    quantized: bool = True,
    ternary_group: int = DEFAULT_TERNARY_GROUP,
    fingerprint: str = "",
    mode: str | None = None,
) -> None:
    """Write weights plus everything needed to reload them, atomically.

    With `quantized` the attention and MLP projection weights are packed
    ternary: five trits per byte, one fp16 scale per group. The rest (biases,
    LayerNorm, the tied embedding) stay at half precision.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    metadata = {
        schema.FORMAT_VERSION: schema.CURRENT_FORMAT,
        schema.MODEL_CONFIG: json.dumps(asdict(model_config), sort_keys=True),
        schema.TRAIN_CONFIG: json.dumps(train_config, sort_keys=True),
        schema.TOKENIZER: json.dumps(tokenizer.to_dict()),
        schema.STEP: str(step),
        schema.VAL_LOSS: f"{val_loss:.6f}",
    }
    if fingerprint:
        metadata[schema.FINGERPRINT] = fingerprint
    if mode not in (None, "pretraining"):
        raise CheckpointError("Only pretraining checkpoints are supported")
    metadata[schema.MODE] = "pretraining"
    if quantized:
        metadata[schema.QUANTIZED] = f"ternary-g{ternary_group}"

    # Write beside the target, then rename: a crash mid-write can never
    # destroy the checkpoint that was already there.
    tmp = path.with_name(path.name + ".tmp")
    try:
        if quantized:
            _save_ternary(model, tmp, metadata, ternary_group)
        else:
            _save_weights(model, str(tmp), metadata)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _save_ternary(model: GPT, path: Path, metadata: dict, group: int) -> None:
    """Pack every quantised layer; keep the rest as fp16."""
    packed = quantize.quantize_model(model, group)
    tensors: dict[str, torch.Tensor] = {}
    for name in packed.tensors:
        tensors[name + _TRITS] = torch.from_numpy(packed.tensors[name])
        tensors[name + _SCALES] = torch.from_numpy(packed.scales[name])

    for name, param in model.named_parameters():
        if name not in packed.tensors:
            tensors[name] = param.detach().cpu().to(torch.float16).contiguous()

    save_file(tensors, str(path), metadata=metadata)


def metadata(path: Path) -> dict[str, str]:
    """Read the header only. Says nothing about the weights."""
    path = Path(path)
    if not path.exists():
        raise CheckpointError(
            f"no checkpoint at {path}; run tritkit.pretrain() to create one"
        )
    try:
        with safe_open(str(path), framework="pt") as handle:
            return dict(handle.metadata() or {})
    except Exception as exc:
        raise CheckpointError(f"{path} is not readable as safetensors ({exc})") from exc


def load(
    path: Path, device: str = "cpu", ternary_group: int | None = None
) -> Checkpoint:
    """Rebuild the model from the header, then load the tensors into it."""
    path = Path(path)
    reader = None
    if path.suffix == ".gguf":
        from ..native import open_ternary, restore

        reader, meta = open_ternary(path)
    else:
        meta = metadata(path)
    try:
        schema.check_version(meta)
        if meta.get(schema.MODE) != "pretraining":
            raise ValueError("Expected a pretraining checkpoint")
    except ValueError as exc:
        raise CheckpointError(f"checkpoint at {path}: {exc}") from exc

    model_config = ModelConfig(**_decoded(meta, schema.MODEL_CONFIG))
    payload = _decoded(meta, schema.TOKENIZER)
    if payload.get("kind") != "bpe":
        raise CheckpointError("Expected a byte-level BPE tokenizer")
    tokenizer = BPETokenizer.from_dict(payload)

    quantize.set_qat(False)
    if schema.QUANTIZED in meta:
        marker = meta[schema.QUANTIZED]
        try:
            stored_group = int(marker.rsplit("g", 1)[1])
        except (IndexError, ValueError) as exc:
            raise CheckpointError(f"unreadable quantization marker {marker!r}") from exc
        if ternary_group is not None and ternary_group != stored_group:
            raise CheckpointError(
                f"checkpoint was saved with ternary group {stored_group}, "
                f"not {ternary_group}"
            )
        model = GPT(model_config, ternary_group=stored_group)
        if reader is None:
            _load_ternary(model, path, stored_group)
        else:
            restore(model, reader, stored_group)
    else:
        group = ternary_group or DEFAULT_TERNARY_GROUP
        model = GPT(model_config, ternary_group=group)
        try:
            _load_weights(model, str(path), strict=True)
        except Exception as exc:
            raise CheckpointError(f"could not load {path}: {exc}") from exc
    model.to(device)
    model.eval()

    try:
        step = int(meta[schema.STEP])
        val_loss = float(meta[schema.VAL_LOSS])
    except (KeyError, ValueError) as exc:
        raise CheckpointError(
            f"checkpoint header in {path} is missing step or val_loss"
        ) from exc
    return Checkpoint(
        model=model,
        model_config=model_config,
        tokenizer=tokenizer,
        step=step,
        val_loss=val_loss,
        mode=meta.get(schema.MODE),
    )


def _load_ternary(model: GPT, path: Path, group: int) -> None:
    """Rebuild the model from packed trits plus whatever stayed in fp16."""
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        keys = set(handle.keys())
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name + _TRITS in keys:
                    packed = handle.get_tensor(name + _TRITS).numpy()
                    scales = handle.get_tensor(name + _SCALES).numpy()
                    param.copy_(
                        quantize.dequantize_tensor(
                            packed, scales, tuple(param.shape), group
                        )
                    )
                elif name in keys:
                    param.copy_(handle.get_tensor(name))
                else:
                    raise CheckpointError(f"checkpoint is missing weights for {name!r}")


def _decoded(meta: dict[str, str], key: str) -> dict:
    if key not in meta:
        raise CheckpointError(
            f"checkpoint header is missing {key!r}; "
            "it was probably written by a different version"
        )
    try:
        return json.loads(meta[key])
    except json.JSONDecodeError as exc:
        raise CheckpointError(f"corrupt {key!r} in checkpoint header ({exc})") from exc
