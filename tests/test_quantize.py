"""Packing must round-trip, the rotation must be lossless, and the rotation
must buy accuracy on the weights a trained model produces."""

import math
from copy import deepcopy

import pytest
import torch
import torch.nn.functional as F

from tritkit.config import ModelConfig
from tritkit.model import GPT, quantize

CFG = ModelConfig(
    vocab_size=32,
    d_model=256,
    n_heads=4,
    n_layers=1,
    block_size=8,
    dropout=0.0,
)


def test_trits_survive_packing():
    trits = torch.randint(-1, 2, (7, 128), dtype=torch.int8)
    packed = quantize.pack_trits(trits)
    assert packed.itemsize == 1
    assert packed.size * quantize.TRITS_PER_BYTE >= trits.numel()
    restored = quantize.unpack_trits(packed, trits.numel())
    assert torch.equal(restored.reshape(trits.shape), trits)


def test_five_trits_fit_in_one_byte():
    assert 3**quantize.TRITS_PER_BYTE <= 256
    assert 3 ** (quantize.TRITS_PER_BYTE + 1) > 256


def test_direct_quantization_matches_qat():
    weight = torch.randn(4, 256)
    packed, scales, shape = quantize.quantize_tensor(weight)
    torch.testing.assert_close(
        quantize.dequantize_tensor(packed, scales, shape),
        quantize.fake_quantize(weight),
        rtol=0,
        atol=1e-7,
    )


def test_group_size_must_divide_the_row():
    with pytest.raises(ValueError):
        quantize.quantize_tensor(torch.randn(4, 96), group=128)


def test_fake_quantize_keeps_the_gradient_path():
    weight = (torch.randn(32, 256) * 0.02).requires_grad_(True)
    faked = quantize.fake_quantize(weight)
    faked.sum().backward()
    assert weight.grad is not None
    assert torch.all(weight.grad == 1.0)
    assert not torch.equal(faked.detach(), weight.detach())


def test_a_narrow_layer_is_left_alone_by_both_paths():
    narrow = torch.randn(16, 32) * 0.02
    assert torch.equal(quantize.fake_quantize(narrow), narrow)

    model = GPT(
        ModelConfig(
            vocab_size=16, d_model=64, n_heads=4, n_layers=1, block_size=8, dropout=0.0
        )
    )
    quantized = quantize.quantize_model(model).tensors
    assert "blocks.0.attn.qkv.weight" not in quantized
    assert "blocks.0.ff.net.2.weight" in quantized


def test_training_path_and_storage_path_agree():
    torch.manual_seed(3)
    weight = torch.randn(32, 256) * 0.02
    trained = quantize.fake_quantize(weight)
    packed, scales, shape = quantize.quantize_tensor(weight)
    stored = quantize.dequantize_tensor(packed, scales, shape)
    # Training and storage both use FP16 scales.
    assert torch.allclose(trained, stored, atol=1e-4)


def test_qat_flag_turns_fake_quantization_on_and_off():
    torch.manual_seed(0)
    model = GPT(CFG)
    x = torch.randint(0, CFG.vocab_size, (2, CFG.block_size))

    frozen, _ = model(x)
    quantize.set_qat(model, True)
    faked, _ = model(x)
    quantize.set_qat(model, False)
    restored, _ = model(x)
    torch.testing.assert_close(restored, frozen)

    assert not torch.allclose(frozen, faked, atol=1e-4)


def test_two_models_choose_qat_independently():
    torch.manual_seed(0)
    training = GPT(CFG)
    inference = deepcopy(training).eval()
    x = torch.randint(0, CFG.vocab_size, (2, CFG.block_size))
    dense, _ = inference(x)

    quantize.set_qat(training, True)
    faked, _ = training(x)
    unchanged, _ = inference(x)
    assert not torch.allclose(dense, faked, atol=1e-4)
    torch.testing.assert_close(dense, unchanged)

    # QAT stays active in evaluation mode, and can be toggled per model.
    quantize.set_qat(inference, True)
    validation, _ = inference(x)
    torch.testing.assert_close(validation, faked)
    quantize.set_qat(training, False)
    frozen, _ = training(x)
    still_quantized, _ = inference(x)
    torch.testing.assert_close(frozen, dense)
    torch.testing.assert_close(still_quantized, faked)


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
    layer = quantize.QuantLinear(128, 128, group=128)
    x = torch.randn(2, 128)

    quantize.set_qat(layer, True)
    layer(x)
    cached = layer._ternary
    layer(x)
    assert layer._ternary is cached


def test_an_in_place_update_rebuilds_the_ternary_weight():
    torch.manual_seed(0)
    layer = quantize.QuantLinear(128, 128, group=128)
    x = torch.randn(2, 128)

    quantize.set_qat(layer, True)
    layer(x)
    _, _, before = layer._ternary
    with torch.no_grad():
        layer.weight.add_(0.05)
    layer(x)
    assert layer._ternary[2] is not before


def test_a_cached_forward_equals_a_freshly_quantized_one():
    torch.manual_seed(0)
    model = GPT(CFG)
    layer = model.blocks[0].attn.qkv
    x = torch.randn(2, CFG.block_size, CFG.d_model)

    quantize.set_qat(layer, True)
    layer(x)
    cached = layer(x)
    fresh = quantize.fake_quantize(layer.weight, layer.group)
    expected = F.linear(x, fresh, layer.bias)

    assert torch.allclose(cached, expected, atol=1e-6, rtol=0)


def test_moving_a_layer_invalidates_cache_and_rebuilds_in_new_dtype():
    layer = quantize.QuantLinear(128, 128, group=128)
    x = torch.randn(2, 128)
    quantize.set_qat(layer, True)
    layer(x)
    assert layer._ternary is not None

    layer = layer.double()
    assert layer._ternary is None
    actual = layer(x.double())
    assert layer._ternary is not None
    assert layer._ternary[2].dtype == torch.float64
    expected = F.linear(
        x.double(), quantize.fake_quantize(layer.weight, layer.group), layer.bias
    )
    torch.testing.assert_close(actual, expected)


def test_replacing_a_parameter_invalidates_cache_even_at_same_version():
    layer = quantize.QuantLinear(128, 128, group=128)
    x = torch.randn(2, 128)
    quantize.set_qat(layer, True)
    layer(x)
    previous = layer._ternary
    replacement = torch.nn.Parameter(torch.zeros_like(layer.weight))
    # Parameter versions start over on replacement; mimic a new tensor with
    # precisely the same version counter as the cached original.
    with torch.no_grad():
        while replacement._version < previous[1]:
            replacement.add_(0)
    layer.weight = replacement
    assert layer.weight._version == previous[1]
    actual = layer(x)
    assert layer._ternary is not previous
    expected = F.linear(
        x, quantize.fake_quantize(layer.weight, layer.group), layer.bias
    )
    torch.testing.assert_close(actual, expected)


def test_disabling_qat_releases_cache():
    layer = quantize.QuantLinear(128, 128, group=128)
    quantize.set_qat(layer, True)
    layer(torch.ones(1, 128))
    assert layer._ternary is not None
    quantize.set_qat(layer, False)
    assert layer._ternary is None


def test_a_real_optimizer_step_changes_what_the_layer_computes():
    torch.manual_seed(0)
    layer = quantize.QuantLinear(128, 128, group=128)
    optimizer = torch.optim.AdamW(layer.parameters(), lr=1e-2)
    x = torch.randn(2, 128)

    quantize.set_qat(layer, True)
    before = layer(x).detach().clone()
    layer(x).sum().backward()
    optimizer.step()
    after = layer(x).detach()

    assert not torch.allclose(before, after, rtol=0.0, atol=1e-9)


def test_dequantized_weights_are_finite():
    torch.manual_seed(0)
    model = GPT(CFG)
    packed = quantize.quantize_model(model)
    logits, _ = model(torch.randint(0, CFG.vocab_size, (2, CFG.block_size)))
    assert torch.isfinite(logits).all()
    assert packed.weight_count > 0
    assert math.isfinite(packed.bits_per_weight)
