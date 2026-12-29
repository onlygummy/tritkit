"""TritKit GGUF v1. TQ1_0 holds unit trits, separate FP16 scales preserve QAT groups."""

import json
from pathlib import Path

import gguf
import numpy as np
import torch
from gguf import quants
from safetensors import safe_open

from .errors import CheckpointError, ExportError
from .model import quantize
from .training import metadata as schema
from .training.checkpoint import _SCALES, _TRITS

ARCH = "tritkit"
HEADER = "tritkit.checkpoint.v1"
TQ = gguf.GGMLQuantizationType.TQ1_0


def write_ternary(source: Path, target: Path):
    tmp = target.with_name(target.name + ".tmp")
    writer = gguf.GGUFWriter(tmp, ARCH, use_temp_file=True)
    try:
        with safe_open(str(source), framework="np") as handle:
            meta = handle.metadata()
            if not any(k.endswith(_TRITS) for k in handle.keys()):
                raise ExportError(
                    "Ternary export requires packed projections. Check ternary_group."
                )
            group = int(meta[schema.QUANTIZED].split("-g")[1])
            writer.add_string(HEADER, json.dumps(meta))
            writer.add_uint32("tritkit.sign_seed", quantize.SIGN_SEED)
            writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
            for key in handle.keys():
                data = handle.get_tensor(key)
                if not key.endswith(_TRITS):
                    writer.add_tensor(key, data)
                    continue
                count = (
                    handle.get_tensor(key.removesuffix(_TRITS) + _SCALES).size * group
                )
                digits = quantize.unpack_trits(data, count).numpy()
                blocks = (
                    np.pad(digits, (0, -count % 256))
                    .astype(np.float32)
                    .reshape(-1, 256)
                )
                packed = quants.quantize(blocks, TQ)
                if not np.array_equal(quants.dequantize(packed, TQ), blocks):
                    raise ExportError(f"TQ1_0 verification failed for {key}")
                writer.add_tensor(key, packed, raw_dtype=TQ)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
        writer.close()
        tmp.replace(target)
    finally:
        writer.close()
        tmp.unlink(missing_ok=True)


def open_ternary(path):
    try:
        reader = gguf.GGUFReader(path)
    except (OSError, ValueError, IndexError, KeyError) as exc:
        raise CheckpointError(f"Cannot read GGUF at {path}") from exc
    header = reader.get_field(HEADER)
    architecture = reader.get_field("general.architecture")
    seed = reader.get_field("tritkit.sign_seed")
    if (
        not header
        or not seed
        or seed.contents() != quantize.SIGN_SEED
        or not architecture
        or architecture.contents() != ARCH
    ):
        raise CheckpointError("Expected a TritKit ternary GGUF v1 file")
    return reader, json.loads(header.contents())


@torch.no_grad()
def restore(model, reader, group):
    tensors = {t.name: t for t in reader.tensors}
    for name, param in model.named_parameters():
        if name in tensors:
            if tuple(tensors[name].data.shape) != tuple(param.shape):
                raise CheckpointError(f"Invalid GGUF tensor shape for {name}")
            param.copy_(torch.from_numpy(tensors[name].data.copy()))
            continue
        trits = tensors.get(name + _TRITS)
        scales = tensors.get(name + _SCALES)
        if (
            trits is None
            or scales is None
            or trits.tensor_type != TQ
            or trits.data.size
            != ((param.numel() + 255) // 256) * gguf.GGML_QUANT_SIZES[TQ][1]
            or scales.data.size * group != param.numel()
        ):
            raise CheckpointError(f"Invalid GGUF projection {name}")
        values = quants.dequantize(trits.data, TQ).reshape(-1)[: param.numel()]
        blocks = torch.from_numpy(values).reshape(-1, group)
        factors = torch.from_numpy(scales.data.astype(np.float32)).reshape(-1, 1)
        param.copy_(quantize.unrotate(blocks * factors).reshape_as(param))
