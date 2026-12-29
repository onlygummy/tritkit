import pytest
import torch

from tritkit.config import ModelConfig
from tritkit.model import GPT


def tiny_cfg(**overrides) -> ModelConfig:
    base = dict(
        vocab_size=32,
        d_model=64,
        n_heads=4,
        n_layers=2,
        block_size=16,
        dropout=0.0,
    )
    base.update(overrides)
    return ModelConfig(**base)


def expected_params(cfg: ModelConfig) -> int:
    d = cfg.d_model
    per_block = 12 * d * d + 9 * d  # qkv, proj, ffn, two layernorms
    return cfg.vocab_size * d + cfg.n_layers * per_block + 2 * d


def test_parameter_count_matches_paper_arithmetic():
    cfg = tiny_cfg()
    assert GPT(cfg).num_params() == expected_params(cfg)


def test_forward_shapes_and_loss():
    cfg = tiny_cfg()
    model = GPT(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, cfg.block_size))
    y = x.roll(-1, dims=1)

    logits, loss = model(x, y)

    assert logits.shape == (2, cfg.block_size, cfg.vocab_size)
    assert loss is not None and loss.ndim == 0 and loss.item() > 0


def test_no_targets_returns_no_loss():
    cfg = tiny_cfg()
    logits, loss = GPT(cfg)(torch.randint(0, cfg.vocab_size, (1, 8)))
    assert logits.shape == (1, 8, cfg.vocab_size)
    assert loss is None


def test_attention_is_causal():
    cfg = tiny_cfg()
    model = GPT(cfg)
    model.eval()
    x = torch.randint(0, cfg.vocab_size, (1, cfg.block_size))
    changed = x.clone()
    changed[0, 5] = (changed[0, 5] + 3) % cfg.vocab_size

    with torch.no_grad():
        before, _ = model(x)
        after, _ = model(changed)

    assert torch.allclose(before[0, :5], after[0, :5], atol=1e-6)
    assert not torch.allclose(before[0, 5:], after[0, 5:], atol=1e-6)


def test_embedding_and_head_share_the_weight():
    model = GPT(tiny_cfg())
    assert model.lm_head.weight is model.wte.weight


def test_hidden_returns_the_state_before_the_head():
    cfg = tiny_cfg()
    model = GPT(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, cfg.block_size))
    hidden = model.hidden(x)
    assert hidden.shape == (2, cfg.block_size, cfg.d_model)


def test_sequence_longer_than_block_size_is_rejected():
    cfg = tiny_cfg(block_size=8)
    model = GPT(cfg)
    with pytest.raises(ValueError):
        model(torch.zeros((1, 9), dtype=torch.long))


def test_ternary_group_reaches_every_quantised_layer():
    model = GPT(tiny_cfg(), ternary_group=16)
    assert model.blocks[0].attn.qkv.group == 16
    assert model.blocks[0].ff.net[0].group == 16


def test_last_logits_match_full_forward_and_project_only_one_position():
    torch.manual_seed(3)
    cfg = tiny_cfg()
    model = GPT(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (2, 8))
    with torch.no_grad():
        full, _ = model(x)
        shapes = []
        hook = model.lm_head.register_forward_pre_hook(
            lambda _, args: shapes.append(args[0].shape)
        )
        try:
            last = model.next_logits(x)
            cached, _ = model.next_logits_cached(x)
        finally:
            hook.remove()
    torch.testing.assert_close(last, full[:, -1], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(last, cached, atol=1e-6, rtol=1e-5)
    assert shapes == [(2, cfg.d_model), (2, cfg.d_model)]


def test_kv_cache_matches_full_prefix_for_single_and_multi_token_suffixes():
    torch.manual_seed(3)
    cfg = tiny_cfg(dropout=0.1)
    model = GPT(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (2, cfg.block_size))
    cache = None
    offset = 0
    with torch.no_grad():
        for width in (2, 1, 4, 1, 8):
            end = offset + width
            logits, cache = model.next_logits_cached(x[:, offset:end], cache)
            expected = model.next_logits(x[:, :end])
            torch.testing.assert_close(logits, expected, atol=1e-6, rtol=1e-5)
            assert len(cache) == cfg.n_layers
            for key, value in cache:
                shape = (2, cfg.n_heads, end, cfg.d_model // cfg.n_heads)
                assert key.shape == value.shape == shape
            offset = end
    assert offset == cfg.block_size
    with pytest.raises(ValueError, match="within block_size"):
        model.next_logits_cached(x[:, :1], cache)


def test_cached_forward_requires_eval_mode():
    model = GPT(tiny_cfg())
    with pytest.raises(ValueError, match="eval mode"):
        model.next_logits_cached(torch.zeros((1, 2), dtype=torch.long))
