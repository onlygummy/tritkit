"""Export a trained checkpoint to GGUF (llama.cpp) or ONNX.

TritKit GGUF preserves packed ternary values. The portable GGUF and ONNX paths dequantize before
export. Portable GGUF targets llama.cpp's ``gptneox`` architecture: pre-norm sequential
blocks, LayerNorm, GELU and RoPE. The model uses adjacent-pair RoPE while
llama.cpp's GPT-NeoX uses split-half (NEOX) RoPE, so query and key rows are
permuted per head on export; value rows and projections stay in model order.

Top-level imports stay free of torch, gguf and onnx so importing ``tritkit``
remains lightweight. Optional packages are loaded only when an export runs.
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path

from .config import normalise_exports
from .data.tokenizer import BOS, END, BPETokenizer
from .errors import ExportError

GGUF_HINT = (
    "GGUF export requires the 'gguf' package; run 'uv sync' or reinstall tritkit"
)
ONNX_HINT = (
    "ONNX export requires the 'onnx' package; install it with "
    "'pip install tritkit[export]' or 'uv sync --extra export'"
)


def write_exports(
    formats,
    *,
    checkpoint_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Write each requested format for one checkpoint.

    Returns a mapping from format name to written path. Files are named after
    the checkpoint stem (``checkpoint.gguf``, ``checkpoint.onnx``) and written
    atomically: a failure never leaves a partial target file.
    """
    names = normalise_exports(formats)
    if not names:
        return {}

    checkpoint_path = Path(checkpoint_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    from .training.checkpoint import load as load_checkpoint

    ckpt = None
    written: dict[str, Path] = {}
    for name in names:
        target = output_dir / f"{checkpoint_path.stem}.{name}"
        if name == "ternary":
            from .native import write_ternary

            target = target.with_suffix(".ternary.gguf")
            write_ternary(checkpoint_path, target)
            written[name] = target
            continue
        if ckpt is None:
            ckpt = load_checkpoint(checkpoint_path)
        if name == "gguf":
            _write_gguf(ckpt, target)
        else:
            _write_onnx(ckpt, target)
        written[name] = target
    return written


def _require(module: str, message: str):
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise ExportError(message) from exc


def _temp_path(target: Path) -> Path:
    return target.with_name(f"{target.stem}.tmp{target.suffix}")


def _permute_neox_rows(weight, n_heads: int):
    """Map adjacent-pair RoPE rows to llama.cpp's split-half NEOX layout."""
    import numpy as np

    rows, cols = weight.shape
    if rows % n_heads:
        raise ExportError(
            f"weight rows ({rows}) are not divisible by n_heads ({n_heads})"
        )
    head_dim = rows // n_heads
    if head_dim % 2:
        raise ExportError(
            f"head dimension {head_dim} must be even for GPT-NeoX RoPE export"
        )
    heads = weight.reshape(n_heads, head_dim, cols)
    # Adjacent (2i, 2i+1) pairs become (i, i + head_dim / 2).
    reordered = np.concatenate((heads[:, 0::2, :], heads[:, 1::2, :]), axis=1)
    return np.ascontiguousarray(reordered).reshape(rows, cols)


def _write_gguf(ckpt, target: Path) -> None:
    """Write a llama.cpp GPT-NeoX GGUF file with tokenizer metadata."""
    gguf = _require("gguf", GGUF_HINT)
    if not isinstance(ckpt.tokenizer, BPETokenizer):
        raise ExportError(
            "GGUF export requires the byte-level BPE tokenizer; this "
            f"checkpoint uses {type(ckpt.tokenizer).__name__}"
        )

    import numpy as np
    import torch
    from gguf import quants

    from .model.gpt import ROPE_BASE

    model = ckpt.model
    cfg = ckpt.model_config
    d_model = cfg.d_model
    n_heads = cfg.n_heads
    head_dim = d_model // n_heads
    if head_dim % 2:
        raise ExportError(
            f"head dimension {head_dim} must be even for GPT-NeoX RoPE export"
        )

    # All 2-D weights share d_model as a dimension, so one divisibility
    # check decides whether the whole GGUF uses Q8_0 or stays F32.
    quantize = d_model % 32 == 0
    q8 = gguf.GGMLQuantizationType.Q8_0
    tmp = _temp_path(target)
    writer = None
    try:
        tmp.unlink(missing_ok=True)
        writer = gguf.GGUFWriter(tmp, "gptneox")
        writer.add_name("tritkit")
        writer.add_context_length(cfg.block_size)
        writer.add_embedding_length(d_model)
        writer.add_block_count(cfg.n_layers)
        writer.add_feed_forward_length(4 * d_model)
        writer.add_head_count(n_heads)
        writer.add_head_count_kv(n_heads)
        writer.add_layer_norm_eps(float(model.ln_f.eps))
        writer.add_rope_dimension_count(head_dim)
        writer.add_rope_freq_base(float(ROPE_BASE))
        writer.add_parallel_residual(False)
        writer.add_file_type(
            int(
                gguf.LlamaFileType.MOSTLY_Q8_0
                if quantize
                else gguf.LlamaFileType.ALL_F32
            )
        )
        if quantize:
            writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
        _add_tokenizer_metadata(writer, ckpt.tokenizer, gguf)

        def as_array(tensor):
            return (
                tensor.detach()
                .to(device="cpu", dtype=torch.float32)
                .contiguous()
                .numpy()
            )

        def add(name: str, array) -> None:
            assert writer is not None
            array = np.ascontiguousarray(array, dtype=np.float32)
            if quantize and array.ndim == 2 and array.shape[-1] % 32 == 0:
                writer.add_tensor(name, quants.quantize(array, q8), raw_dtype=q8)
            else:
                writer.add_tensor(name, array)

        def add_bias(name: str, module, size: int) -> None:
            if module.bias is not None:
                add(name, as_array(module.bias))
            else:
                add(name, np.zeros(size, dtype=np.float32))

        add("token_embd.weight", as_array(model.wte.weight))
        add("output.weight", as_array(model.lm_head.weight))
        add("output_norm.weight", as_array(model.ln_f.weight))
        add("output_norm.bias", as_array(model.ln_f.bias))

        for index, block in enumerate(model.blocks):
            prefix = f"blk.{index}"
            add(f"{prefix}.attn_norm.weight", as_array(block.ln1.weight))
            add(f"{prefix}.attn_norm.bias", as_array(block.ln1.bias))

            qkv = as_array(block.attn.qkv.weight)
            q = _permute_neox_rows(qkv[:d_model], n_heads)
            k = _permute_neox_rows(qkv[d_model : 2 * d_model], n_heads)
            v = qkv[2 * d_model :]
            add(
                f"{prefix}.attn_qkv.weight",
                np.concatenate((q, k, v), axis=0),
            )
            add_bias(f"{prefix}.attn_qkv.bias", block.attn.qkv, 3 * d_model)
            add(
                f"{prefix}.attn_output.weight",
                as_array(block.attn.proj.weight),
            )
            add_bias(f"{prefix}.attn_output.bias", block.attn.proj, d_model)

            ffn = block.ff.net
            add(f"{prefix}.ffn_norm.weight", as_array(block.ln2.weight))
            add(f"{prefix}.ffn_norm.bias", as_array(block.ln2.bias))
            add(f"{prefix}.ffn_up.weight", as_array(ffn[0].weight))
            add_bias(f"{prefix}.ffn_up.bias", ffn[0], 4 * d_model)
            add(f"{prefix}.ffn_down.weight", as_array(ffn[2].weight))
            add_bias(f"{prefix}.ffn_down.bias", ffn[2], d_model)

        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        writer = None
        os.replace(tmp, target)
    except ExportError:
        raise
    except Exception as exc:
        raise ExportError(f"GGUF export failed: {exc}") from exc
    finally:
        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass
        tmp.unlink(missing_ok=True)


def _add_tokenizer_metadata(writer, tokenizer, gguf) -> None:
    """Write the GPT-2 byte-level BPE vocabulary llama.cpp expects."""
    payload = tokenizer.to_dict().get("payload", {})
    model = payload.get("model", {})
    vocab = model.get("vocab")
    if not isinstance(vocab, dict) or not vocab:
        raise ExportError("GGUF export could not read the BPE vocabulary")

    added = payload.get("added_tokens", [])
    tokens: list[str | None] = [None] * len(vocab)
    for token, index in vocab.items():
        tokens[index] = token
    for item in added:
        if not isinstance(item, dict):
            continue
        index = item.get("id")
        if isinstance(index, int) and 0 <= index < len(tokens):
            if tokens[index] is None:
                tokens[index] = item.get("content")
    if any(token is None for token in tokens):
        raise ExportError("BPE vocabulary ids are not contiguous from zero")
    token_list = [token for token in tokens if token is not None]

    special = {
        int(item["id"])
        for item in added
        if isinstance(item, dict) and item.get("special")
    }
    token_types = [
        int(gguf.TokenType.CONTROL if index in special else gguf.TokenType.NORMAL)
        for index in range(len(token_list))
    ]
    merges = [
        merge if isinstance(merge, str) else " ".join(merge)
        for merge in model.get("merges", [])
    ]

    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("gpt-2")
    writer.add_token_list(token_list)
    writer.add_token_types(token_types)
    if merges:
        writer.add_token_merges(merges)
    writer.add_bos_token_id(int(tokenizer.special(BOS)))
    writer.add_eos_token_id(int(tokenizer.special(END)))
    writer.add_add_bos_token(False)
    writer.add_add_eos_token(False)


def _write_onnx(ckpt, target: Path) -> None:
    """Write a logits-only ONNX graph with dynamic batch and sequence axes."""
    onnx = _require("onnx", ONNX_HINT)
    import torch

    class Logits(torch.nn.Module):
        def __init__(self, model) -> None:
            super().__init__()
            self.model = model

        def forward(self, input_ids):
            return self.model(input_ids)[0]

    model = ckpt.model
    model.eval()
    wrapper = Logits(model).eval()
    seq_len = min(4, ckpt.model_config.block_size)
    dummy = torch.zeros((1, seq_len), dtype=torch.long)
    tmp = _temp_path(target)
    try:
        tmp.unlink(missing_ok=True)
        torch.onnx.export(
            wrapper,
            (dummy,),
            str(tmp),
            dynamo=False,
            opset_version=17,
            input_names=["input_ids"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "sequence"},
                "logits": {0: "batch", 1: "sequence"},
            },
        )
        onnx.checker.check_model(onnx.load(str(tmp)))
        os.replace(tmp, target)
    except ExportError:
        raise
    except Exception as exc:
        raise ExportError(f"ONNX export failed: {exc}") from exc
    finally:
        tmp.unlink(missing_ok=True)
