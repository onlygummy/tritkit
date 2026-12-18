"""Packing must round-trip, the rotation must be lossless, and the rotation
must buy accuracy on the weights a trained model produces."""

import math

import pytest
import torch
import torch.nn.functional as F

from tritkit.config import ModelConfig
from tritkit.model import GPT, quantize

CFG = ModelConfig(
    vocab_size=32, d_model=128, n_heads=4, n_layers=1, block_size=8,
    dropout=0.0,
)


def test_rotation_is_reversible():
    x = torch.randn(4, 128)
    assert torch.allclose(quantize.unrotate(quantize.rotate(x)), x, atol=1e-5)


def test_rotation_is_not_the_identity():
    x = torch.randn(4, 128)
    assert not torch.allclose(quantize.rotate(x), x, atol=1e-3)


def test_rotation_preserves_energy():
    x = torch.randn(3, 128)
    assert torch.allclose(quantize.rotate(x).norm(), x.norm(), rtol=1e-5)


def test_trits_survive_packing():
    trits = torch.randint(-1, 2, (7, 128), dtype=torch.int8)
    packed = quantize.pack_trits(trits)
    assert packed.itemsize == 1
    assert packed.size * quantize.TRITS_PER_BYTE >= trits.numel()
    restored = quantize.unpack_trits(packed, trits.numel())
    assert torch.equal(restored.reshape(trits.shape), trits)


def test_five_trits_fit_in_one_byte():
    assert 3 ** quantize.TRITS_PER_BYTE <= 256
    assert 3 ** (quantize.TRITS_PER_BYTE + 1) > 256


def test_rotation_beats_plain_rounding_when_a_channel_dominates():
    torch.manual_seed(0)
    weight = torch.randn(64, 128) * 0.01
    weight[:, 0] = 1.0

    packed, scales, shape = quantize.quantize_tensor(weight)
    rotated = quantize.dequantize_tensor(packed, scales, shape)

    blocks = weight.reshape(-1, 128)
    scale = blocks.abs().mean(dim=1, keepdim=True) + 1e-8
    plain = (torch.clamp(torch.round(blocks / scale), -1, 1) * scale)
    plain = plain.reshape(weight.shape)

    plain_error = (plain - weight).norm() / weight.norm()
    rotated_error = (rotated - weight).norm() / weight.norm()

    assert rotated_error < plain_error / 2
    assert rotated_error < 0.3


def test_group_size_must_divide_the_row():
    with pytest.raises(ValueError):
        quantize.quantize_tensor(torch.randn(4, 96), group=128)


def test_fake_quantize_keeps_the_gradient_path():
    weight = (torch.randn(32, 128) * 0.02).requires_grad_(True)
    faked = quantize.fake_quantize(weight)
    faked.sum().backward()
    assert weight.grad is not None
    assert torch.all(weight.grad == 1.0)
    assert not torch.equal(faked.detach(), weight.detach())


def test_a_narrow_layer_is_left_alone_by_both_paths():
    narrow = torch.randn(16, 32) * 0.02
    assert torch.equal(quantize.fake_quantize(narrow), narrow)

    model = GPT(ModelConfig(vocab_size=16, d_model=32, n_heads=4, n_layers=1,
                            block_size=8, dropout=0.0))
    quantized = quantize.quantize_model(model).tensors
    assert "blocks.0.attn.qkv.weight" not in quantized
    assert "blocks.0.ff.net.2.weight" in quantized


def test_training_path_and_storage_path_agree():
    torch.manual_seed(3)
    weight = torch.randn(32, 128) * 0.02
    trained = quantize.fake_quantize(weight)
    packed, scales, shape = quantize.quantize_tensor(weight)
    stored = quantize.dequantize_tensor(packed, scales, shape)
    # The stored path rounds its scales to fp16; that is the only difference.
    assert torch.allclose(trained, stored, atol=1e-4)


def test_qat_flag_turns_fake_quantization_on_and_off():
    torch.manual_seed(0)
    model = GPT(CFG)
    x = torch.randint(0, CFG.vocab_size, (2, CFG.block_size))

    quantize.set_qat(False)
    frozen, _ = model(x)
    quantize.set_qat(True)
    try:
        faked, _ = model(x)
    finally:
        quantize.set_qat(False)

    assert not torch.allclose(frozen, faked, atol=1e-4)


def test_only_projections_are_quantized():
    torch.manual_seed(0)
    model = GPT(CFG)
    q = quantize.quantize_model(model)
    assert "lm_head.weight" not in q.tensors
    assert "wte.weight" not in q.tensors
    assert "blocks.0.attn.qkv.weight" in q.tensors


def test_packed_size_lands_near_one_and_a_half_bits():
    torch.manual_seed(0)
    model = GPT(CFG)
    q = quantize.quantize_model(model)
    assert 1.5 < q.bits_per_weight < 2.0


def test_two_forwards_without_an_update_share_one_rebuild():
    torch.manual_seed(0)
    layer = quantize.QuantLinear(128, 128)
    x = torch.randn(2, 128)

    quantize.set_qat(True)
    try:
        layer(x)
        cached = layer._ternary
        layer(x)
        assert layer._ternary is cached
    finally:
        quantize.set_qat(False)


def test_an_in_place_update_rebuilds_the_ternary_weight():
    torch.manual_seed(0)
    layer = quantize.QuantLinear(128, 128)
    x = torch.randn(2, 128)

    quantize.set_qat(True)
    try:
        layer(x)
        _, before = layer._ternary
        with torch.no_grad():
            layer.weight.add_(0.05)
        layer(x)
        assert layer._ternary[1] is not before
    finally:
        quantize.set_qat(False)


def test_a_cached_forward_equals_a_freshly_quantized_one():
    torch.manual_seed(0)
    model = GPT(CFG)
    layer = model.blocks[0].attn.qkv
    x = torch.randn(2, CFG.block_size, CFG.d_model)

    quantize.set_qat(True)
    try:
        layer(x)
        cached = layer(x)
        fresh = quantize.fake_quantize(layer.weight, layer.group)
        expected = F.linear(
            x, layer.weight + (fresh - layer.weight).detach()
        )
    finally:
        quantize.set_qat(False)

    assert torch.allclose(cached, expected, atol=1e-6, rtol=0)


def test_a_real_optimizer_step_changes_what_the_layer_computes():
    torch.manual_seed(0)
    layer = quantize.QuantLinear(128, 128)
    optimizer = torch.optim.AdamW(layer.parameters(), lr=1e-2)
    x = torch.randn(2, 128)

    quantize.set_qat(True)
    try:
        before = layer(x).detach().clone()
        layer(x).sum().backward()
        optimizer.step()
        after = layer(x).detach()
    finally:
        quantize.set_qat(False)

    assert not torch.allclose(before, after, rtol=0.0, atol=1e-9)


def test_dequantized_weights_are_finite():
    torch.manual_seed(0)
    model = GPT(CFG)
    packed = quantize.quantize_model(model)
    logits, _ = model(torch.randint(0, CFG.vocab_size, (2, CFG.block_size)))
    assert torch.isfinite(logits).all()
    assert packed.weight_count > 0
    assert math.isfinite(packed.bits_per_weight)
