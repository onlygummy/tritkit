import pytest
import torch
from safetensors import safe_open

from tritkit.config import ModelConfig
from tritkit.data.tokenizer import BPETokenizer
from tritkit.errors import CheckpointError
from tritkit.model import GPT, quantize
from tritkit.training import checkpoint

TOKENIZER = BPETokenizer.train("abc def\n")


def tiny_model(d_model=32, n_heads=2, n_layers=2):
    cfg = ModelConfig(
        vocab_size=TOKENIZER.vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        block_size=8,
        dropout=0.0,
    )
    torch.manual_seed(0)
    return GPT(cfg, ternary_group=128), cfg


def write(path, model, cfg, **overrides):
    args = dict(
        model_config=cfg,
        train_config={"max_steps": 10},
        tokenizer=TOKENIZER,
        step=7,
        val_loss=1.2345,
        quantized=False,
        fingerprint="fp",
    )
    args.update(overrides)
    checkpoint.save(path, model, **args)
    return path


def test_roundtrip_restores_every_weight(tmp_path):
    model, cfg = tiny_model()
    path = write(tmp_path / "ckpt.safetensors", model, cfg)
    loaded = checkpoint.load(path)
    for name, tensor in model.state_dict().items():
        assert torch.equal(loaded.model.state_dict()[name], tensor), name


@pytest.mark.parametrize("quantized", [False, True])
def test_checkpoint_loading_does_not_change_another_models_qat(tmp_path, quantized):
    model, cfg = tiny_model(d_model=128, n_heads=4, n_layers=1)
    x = torch.randint(0, cfg.vocab_size, (2, cfg.block_size))
    dense, _ = model(x)
    quantize.set_qat(model, True)
    before, _ = model(x)
    path = write(
        tmp_path / "ckpt.safetensors",
        model,
        cfg,
        quantized=quantized,
        ternary_group=128,
    )
    loaded = checkpoint.load(path, ternary_group=128)
    after, _ = model(x)

    assert not torch.allclose(dense, before, atol=1e-4)
    torch.testing.assert_close(before, after)
    assert all(
        module.qat_enabled
        for module in model.modules()
        if isinstance(module, quantize.QuantLinear)
    )
    assert all(
        not module.qat_enabled
        for module in loaded.model.modules()
        if isinstance(module, quantize.QuantLinear)
    )


def test_header_carries_config_and_metrics(tmp_path):
    model, cfg = tiny_model()
    path = write(
        tmp_path / "ckpt.safetensors", model, cfg, step=42, val_loss=0.500000123456789
    )
    loaded = checkpoint.load(path)
    assert loaded.model_config == cfg
    assert loaded.tokenizer.to_dict() == TOKENIZER.to_dict()
    assert loaded.step == 42
    assert loaded.val_loss == 0.500000123456789
    assert checkpoint.metadata(path)["llm.fingerprint"] == "fp"
    assert "max_steps" in checkpoint.metadata(path)["llm.train_config"]


def test_tied_weights_are_stored_once_and_re_tied(tmp_path):
    model, cfg = tiny_model()
    path = write(tmp_path / "ckpt.safetensors", model, cfg)
    with safe_open(str(path), framework="pt") as handle:
        stored = set(handle.keys())
    assert len(stored) == len(model.state_dict()) - 1
    assert "wte.weight" not in stored
    assert checkpoint.metadata(path)["wte.weight"] == "lm_head.weight"
    loaded = checkpoint.load(path)
    assert loaded.model.lm_head.weight is loaded.model.wte.weight


def test_metadata_is_readable_without_building_the_model(tmp_path):
    model, cfg = tiny_model()
    path = write(tmp_path / "ckpt.safetensors", model, cfg, step=99)
    meta = checkpoint.metadata(path)
    assert meta["llm.step"] == "99"
    assert "llm.model_config" in meta
    assert "llm.tokenizer" in meta


def test_mode_is_stored_and_loaded(tmp_path):
    model, cfg = tiny_model()
    path = write(tmp_path / "mode.safetensors", model, cfg, mode="pretraining")
    assert checkpoint.metadata(path)["llm.mode"] == "pretraining"
    assert checkpoint.load(path).mode == "pretraining"

    plain = write(tmp_path / "plain.safetensors", model, cfg)
    assert checkpoint.load(plain).mode == "pretraining"


def test_checkpoint_records_format_version_and_rejects_unknown(tmp_path, monkeypatch):
    model, cfg = tiny_model()
    path = write(tmp_path / "ckpt.safetensors", model, cfg)
    meta = checkpoint.metadata(path)
    assert meta["llm.format_version"] == "3"

    real = checkpoint.metadata

    def fake_metadata(target):
        changed = real(target)
        changed["llm.format_version"] = "999"
        return changed

    monkeypatch.setattr(checkpoint, "metadata", fake_metadata)
    with pytest.raises(CheckpointError):
        checkpoint.load(path)


def test_missing_file_raises_checkpoint_error(tmp_path):
    with pytest.raises(CheckpointError):
        checkpoint.load(tmp_path / "nope.safetensors")


def test_corrupt_file_raises_checkpoint_error(tmp_path):
    path = tmp_path / "bad.safetensors"
    path.write_bytes(b"not safetensors")
    with pytest.raises(CheckpointError):
        checkpoint.metadata(path)


def ternary_model():
    cfg = ModelConfig(
        vocab_size=TOKENIZER.vocab_size,
        d_model=128,
        n_heads=4,
        n_layers=1,
        block_size=8,
        dropout=0.0,
    )
    torch.manual_seed(0)
    return GPT(cfg, ternary_group=128), cfg


def test_ternary_checkpoint_round_trips(tmp_path):
    model, cfg = ternary_model()
    path = tmp_path / "ckpt.safetensors"
    checkpoint.save(
        path,
        model,
        model_config=cfg,
        train_config={},
        tokenizer=TOKENIZER,
        step=11,
        val_loss=1.5,
        quantized=True,
        ternary_group=128,
        fingerprint="fp",
    )
    assert checkpoint.metadata(path)["llm.quantized"] == "ternary-g128"

    loaded = checkpoint.load(path)
    assert loaded.model_config == cfg
    assert loaded.step == 11
    assert loaded.model.lm_head.weight is loaded.model.wte.weight
    tokens = torch.randint(0, cfg.vocab_size, (2, cfg.block_size))
    logits, _ = loaded.model(tokens)
    assert torch.isfinite(logits).all()


def test_ternary_file_is_smaller_than_fp32(tmp_path):
    model, cfg = ternary_model()
    plain = tmp_path / "plain.safetensors"
    ternary = tmp_path / "ternary.safetensors"
    checkpoint.save(
        plain,
        model,
        model_config=cfg,
        train_config={},
        tokenizer=TOKENIZER,
        step=1,
        val_loss=1.0,
        quantized=False,
    )
    checkpoint.save(
        ternary,
        model,
        model_config=cfg,
        train_config={},
        tokenizer=TOKENIZER,
        step=1,
        val_loss=1.0,
        quantized=True,
        ternary_group=128,
    )
    assert ternary.stat().st_size < plain.stat().st_size / 4


def test_ternary_group_is_recorded_and_checked(tmp_path):
    model, cfg = ternary_model()
    path = tmp_path / "ckpt.safetensors"
    checkpoint.save(
        path,
        model,
        model_config=cfg,
        train_config={},
        tokenizer=TOKENIZER,
        step=1,
        val_loss=1.0,
        quantized=True,
        ternary_group=64,
    )
    assert checkpoint.metadata(path)["llm.quantized"] == "ternary-g64"
    loaded = checkpoint.load(path)
    assert loaded.model.blocks[0].attn.qkv.group == 64

    with pytest.raises(CheckpointError):
        checkpoint.load(path, ternary_group=128)


def test_fp32_checkpoint_is_not_marked_quantized(tmp_path):
    model, cfg = tiny_model()
    path = write(tmp_path / "plain.safetensors", model, cfg)
    assert "llm.quantized" not in checkpoint.metadata(path)
    loaded = checkpoint.load(path)
    assert torch.allclose(loaded.model.wte.weight, model.wte.weight, atol=0, rtol=0)


@pytest.mark.parametrize(
    "key,value",
    [
        ("llm.format_version", "1"),
        ("llm.format_version", None),
        ("llm.mode", "instruction"),
        ("llm.mode", None),
    ],
)
def test_reject_legacy_checkpoint(tmp_path, monkeypatch, key, value):
    model, cfg = tiny_model()
    path = write(tmp_path / "v1.safetensors", model, cfg)
    header = checkpoint.metadata(path)
    if value is None:
        del header[key]
    else:
        header[key] = value
    monkeypatch.setattr(checkpoint, "metadata", lambda _: header)
    with pytest.raises(CheckpointError):
        checkpoint.load(path)
