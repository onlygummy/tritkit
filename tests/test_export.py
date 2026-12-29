import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

import tritkit.export as export_mod
from tritkit.config import ModelConfig
from tritkit.data.tokenizer import BOS, END, BPETokenizer
from tritkit.errors import ConfigError, ExportError
from tritkit.model import GPT
from tritkit.model.gpt import Rotary
from tritkit.training import checkpoint

TEXT = (
    "The quick brown fox jumps over the lazy dog. "
    "Hello world, this is a small bilingual corpus: "
    "สวัสดีชาวโลก. "
) * 12


@pytest.fixture(scope="module")
def bpe_tokenizer():
    return BPETokenizer.train(TEXT, vocab_size=320)


def write_checkpoint(
    path: Path,
    tokenizer,
    *,
    d_model: int = 16,
    n_heads: int = 2,
    n_layers: int = 2,
    block_size: int = 8,
    quantized: bool = False,
    group: int = 16,
) -> ModelConfig:
    cfg = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        block_size=block_size,
        dropout=0.0,
    )
    torch.manual_seed(0)
    model = GPT(cfg, ternary_group=group)
    checkpoint.save(
        path,
        model,
        model_config=cfg,
        train_config={"max_steps": 1},
        tokenizer=tokenizer,
        step=1,
        val_loss=1.0,
        quantized=quantized,
        ternary_group=group,
        mode="pretraining",
    )
    return cfg


def field(reader, key: str):
    value = reader.get_field(key)
    assert value is not None, key
    return value.contents()


def tensor_by_name(reader):
    return {tensor.name: tensor for tensor in reader.tensors}


def test_write_exports_with_no_formats_does_nothing(tmp_path):
    written = export_mod.write_exports(
        (),
        checkpoint_path=tmp_path / "missing.safetensors",
        output_dir=tmp_path / "out",
    )
    assert written == {}
    assert not (tmp_path / "out").exists()


def test_unknown_export_format_is_rejected(tmp_path):
    with pytest.raises(ConfigError):
        export_mod.write_exports(
            ("pt",),
            checkpoint_path=tmp_path / "missing.safetensors",
            output_dir=tmp_path / "out",
        )


def test_gguf_export_writes_gptneox_tensors_metadata_and_tokenizer(
    tmp_path, bpe_tokenizer
):
    gguf = pytest.importorskip("gguf")
    path = tmp_path / "ckpt.safetensors"
    cfg = write_checkpoint(path, bpe_tokenizer, quantized=True, group=256, d_model=256)
    loaded = checkpoint.load(path)

    written = export_mod.write_exports(
        ["ternary"], checkpoint_path=path, output_dir=tmp_path / "out"
    )

    target = tmp_path / "out" / "ckpt.ternary.gguf"
    assert written == {"ternary": target}
    assert target.exists()

    reader = gguf.GGUFReader(str(target))
    tensors = tensor_by_name(reader)
    expected_names = {
        "token_embd.weight",
        "output.weight",
        "output_norm.weight",
        "output_norm.bias",
    }
    for index in range(cfg.n_layers):
        prefix = f"blk.{index}"
        expected_names |= {
            f"{prefix}.attn_norm.weight",
            f"{prefix}.attn_norm.bias",
            f"{prefix}.attn_qkv.weight",
            f"{prefix}.attn_qkv.bias",
            f"{prefix}.attn_output.weight",
            f"{prefix}.attn_output.bias",
            f"{prefix}.ffn_norm.weight",
            f"{prefix}.ffn_norm.bias",
            f"{prefix}.ffn_up.weight",
            f"{prefix}.ffn_up.bias",
            f"{prefix}.ffn_down.weight",
            f"{prefix}.ffn_down.bias",
        }
    assert set(tensors) == expected_names

    d_model = cfg.d_model
    assert field(reader, "general.architecture") == "gptneox"
    assert field(reader, "general.file_type") == int(gguf.LlamaFileType.MOSTLY_TQ1_0)
    assert field(reader, "gptneox.context_length") == cfg.block_size
    assert field(reader, "gptneox.embedding_length") == d_model
    assert field(reader, "gptneox.block_count") == cfg.n_layers
    assert field(reader, "gptneox.feed_forward_length") == 4 * d_model
    assert field(reader, "gptneox.attention.head_count") == cfg.n_heads
    assert field(reader, "gptneox.attention.head_count_kv") == cfg.n_heads
    assert field(reader, "gptneox.attention.layer_norm_epsilon") == pytest.approx(1e-5)
    assert field(reader, "gptneox.rope.dimension_count") == d_model // cfg.n_heads
    assert field(reader, "gptneox.rope.freq_base") == pytest.approx(10000.0)
    assert field(reader, "gptneox.use_parallel_residual") is False
    assert field(reader, "tokenizer.ggml.model") == "gpt2"
    assert field(reader, "tokenizer.ggml.pre") == "gpt-2"
    assert field(reader, "tokenizer.ggml.bos_token_id") == bpe_tokenizer.special(BOS)
    assert field(reader, "tokenizer.ggml.eos_token_id") == bpe_tokenizer.special(END)
    assert field(reader, "tokenizer.ggml.add_bos_token") is False
    assert field(reader, "tokenizer.ggml.add_eos_token") is False

    payload = bpe_tokenizer.to_dict()["payload"]
    vocab = payload["model"]["vocab"]
    expected_tokens = [None] * len(vocab)
    for token, index in vocab.items():
        expected_tokens[index] = token
    assert field(reader, "tokenizer.ggml.tokens") == expected_tokens
    expected_merges = [
        pair if isinstance(pair, str) else " ".join(pair)
        for pair in payload["model"]["merges"]
    ]
    assert field(reader, "tokenizer.ggml.merges") == expected_merges
    token_types = field(reader, "tokenizer.ggml.token_type")
    assert len(token_types) == len(expected_tokens)
    for marker in (BOS, "\x02", END):
        assert token_types[bpe_tokenizer.special(marker)] == int(gguf.TokenType.CONTROL)

    tq = gguf.GGMLQuantizationType.TQ1_0
    assert sum(t.tensor_type == tq for t in reader.tensors) == 4 * cfg.n_layers
    # GGUF stores dimensions innermost-first (ggml ne order), the reverse of
    # the numpy row-major shape. llama.cpp expects these ne shapes.
    assert tensors["token_embd.weight"].shape.tolist() == [d_model, cfg.vocab_size]
    assert tensors["output.weight"].shape.tolist() == [d_model, cfg.vocab_size]
    assert tensors["blk.0.attn_qkv.weight"].shape.tolist() == [d_model, 3 * d_model]
    assert tensors["blk.0.ffn_up.weight"].shape.tolist() == [d_model, 4 * d_model]
    assert tensors["blk.0.ffn_down.weight"].shape.tolist() == [4 * d_model, d_model]

    model = loaded.model
    np.testing.assert_allclose(
        tensors["token_embd.weight"].data,
        model.wte.weight.detach().cpu().float().numpy(),
    )
    np.testing.assert_allclose(
        tensors["output.weight"].data,
        model.lm_head.weight.detach().cpu().float().numpy(),
    )
    np.testing.assert_allclose(
        tensors["output_norm.weight"].data,
        model.ln_f.weight.detach().cpu().float().numpy(),
    )

    head_dim = d_model // cfg.n_heads

    def permute(block: np.ndarray) -> np.ndarray:
        heads = block.reshape(cfg.n_heads, head_dim, d_model)
        return np.concatenate((heads[:, 0::2, :], heads[:, 1::2, :]), axis=1).reshape(
            d_model, d_model
        )

    src = model.blocks[0].attn.qkv.weight.detach().cpu().float().numpy()
    expected_qkv = np.concatenate(
        (
            permute(src[:d_model]),
            permute(src[d_model : 2 * d_model]),
            src[2 * d_model :],
        ),
        axis=0,
    )
    np.testing.assert_allclose(
        gguf.quants.dequantize(tensors["blk.0.attn_qkv.weight"].data, tq), expected_qkv
    )
    np.testing.assert_allclose(
        tensors["blk.0.attn_qkv.bias"].data,
        np.zeros(3 * d_model, dtype=np.float32),
    )
    np.testing.assert_allclose(
        gguf.quants.dequantize(tensors["blk.0.attn_output.weight"].data, tq),
        model.blocks[0].attn.proj.weight.detach().cpu().float().numpy(),
    )
    np.testing.assert_allclose(
        tensors["blk.0.attn_output.bias"].data,
        np.zeros(d_model, dtype=np.float32),
    )
    np.testing.assert_allclose(
        tensors["blk.0.ffn_up.bias"].data,
        model.blocks[0].ff.net[0].bias.detach().cpu().float().numpy(),
    )
    np.testing.assert_allclose(
        tensors["blk.0.ffn_down.bias"].data,
        model.blocks[0].ff.net[2].bias.detach().cpu().float().numpy(),
    )


def test_neox_row_permutation_matches_split_half_rope():
    head_dim = 8
    rotary = Rotary(head_dim, max_len=16)
    q = torch.randn(1, 1, 16, head_dim)
    adjacent = rotary(q)

    def permute(x):
        return torch.cat((x[..., 0::2], x[..., 1::2]), dim=-1)

    def neox_rotate(x):
        cos = rotary.cos.view(1, 1, 16, -1)
        sin = rotary.sin.view(1, 1, 16, -1)
        half = head_dim // 2
        first, second = x[..., :half], x[..., half:]
        return torch.cat(
            (first * cos - second * sin, first * sin + second * cos), dim=-1
        )

    torch.testing.assert_close(neox_rotate(permute(q)), permute(adjacent))


def test_failed_export_keeps_existing_target_and_removes_temp(
    tmp_path, monkeypatch, bpe_tokenizer
):
    path = tmp_path / "ckpt.safetensors"
    write_checkpoint(path, bpe_tokenizer, quantized=True, group=256, d_model=256)
    out = tmp_path / "out"
    out.mkdir()
    target = out / "ckpt.ternary.gguf"
    target.write_bytes(b"previous")

    def fail_replace(source, destination):
        raise OSError("disk full")

    monkeypatch.setattr(export_mod.os, "replace", fail_replace)
    with pytest.raises(ExportError, match="disk full"):
        export_mod.write_exports(["ternary"], checkpoint_path=path, output_dir=out)

    assert target.read_bytes() == b"previous"
    assert not (out / "ckpt.ternary.tmp.gguf").exists()


def test_llama_cpp_loads_and_generates_from_exported_gguf(tmp_path, bpe_tokenizer):
    """Exercise the external runtime, not only our own GGUF reader."""
    configured = os.environ.get("TRITKIT_LLAMA_COMPLETION")
    executable = configured or shutil.which("llama-completion")
    if executable is None:
        pytest.skip(
            "llama-completion not installed; set TRITKIT_LLAMA_COMPLETION "
            "or add it to PATH to run the real runtime integration test"
        )
    if configured is not None and not Path(configured).is_file():
        pytest.fail(f"Configured llama-completion does not exist: {configured}")

    checkpoint_path = tmp_path / "model.safetensors"
    write_checkpoint(
        checkpoint_path,
        bpe_tokenizer,
        d_model=256,
        n_layers=1,
        block_size=64,
        quantized=True,
        group=256,
    )
    target = export_mod.write_exports(
        ["ternary"], checkpoint_path=checkpoint_path, output_dir=tmp_path
    )["ternary"]
    # An untrained random model may generate only control or incomplete UTF-8
    # bytes; visible text is not a model-quality assertion. Bias one printable
    # vocabulary token to verify that the real runtime generates/decodes tokens
    # deterministically rather than relying on random untrained output.
    printable = bpe_tokenizer.encode("A")
    assert len(printable) == 1
    result = subprocess.run(
        [
            str(executable),
            "-m",
            str(target.resolve()),
            "-p",
            "สวัสดี",
            "-no-cnv",
            "--no-display-prompt",
            "--ignore-eos",
            "--special",
            "--temp",
            "0",
            "--logit-bias",
            f"{printable[0]}+100",
            "-c",
            "64",
            "-ngl",
            "0",
            "-n",
            "4",
            "-t",
            "1",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "AAAA", result.stderr
