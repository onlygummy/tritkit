"""Regression coverage for corpus limits, epoch sampling and stable evaluation."""

from importlib import import_module

import numpy as np
import pytest
import torch

from tritkit import DatasetConfig, ModelConfig, TrainConfig, pretrain
from tritkit.data.batching import EpochSampler, draw_starts, fixed_eval_starts
from tritkit.errors import ConfigError, DataError
from tritkit.training import engine, resources


def test_epoch_sampler_covers_all_full_windows_before_repeating():
    data = np.arange(22, dtype=np.uint16)
    sampler = EpochSampler(len(data), 4, seed=7)
    starts = np.concatenate(
        [draw_starts(data, 4, 2, sampler), draw_starts(data, 4, 5, sampler)]
    )
    assert np.array_equal(np.sort(starts[:5]), [0, 4, 8, 12, 16])
    assert len(set(starts[5:])) == 2
    assert sampler.position == 7


def test_epoch_sampler_continues_exactly_from_saved_update_count():
    data = np.arange(122, dtype=np.uint16)
    effective_batch = 7
    block_size = 4
    first = EpochSampler(len(data), block_size, seed=2)
    first.draw(5 * effective_batch)  # five completed updates, crossing an epoch
    expected = first.draw(effective_batch)
    resumed = EpochSampler(len(data), block_size, seed=2, position=5 * effective_batch)
    np.testing.assert_array_equal(resumed.draw(effective_batch), expected)


def test_epoch_sampler_draw_grouping_does_not_change_window_order():
    one = EpochSampler(41, 4, seed=0).draw(30)
    sampler = EpochSampler(41, 4, seed=0)
    many = np.concatenate([sampler.draw(3) for _ in range(10)])
    np.testing.assert_array_equal(one, many)


def test_fixed_eval_windows_are_unique_bounded_and_do_not_advance_rng():
    rng = np.random.default_rng(42)
    state = rng.bit_generator.state
    one = fixed_eval_starts(41, 4, 20, rng)
    two = fixed_eval_starts(41, 4, 20, rng)
    np.testing.assert_array_equal(one, two)
    assert np.array_equal(np.sort(one), np.arange(0, 40, 4))
    assert rng.bit_generator.state == state
    small = fixed_eval_starts(41, 4, 3, rng)
    assert len(small) == len(set(small)) == 3


def test_evaluate_is_stable_across_microbatches(monkeypatch):
    cfg = TrainConfig(effective_batch=8, batch_size=4, eval_batches=1)
    model_cfg = ModelConfig(d_model=16, n_heads=2, n_layers=1, block_size=4)
    data = np.arange(41, dtype=np.uint16)
    model = torch.nn.Linear(1, 1)
    model.train()
    cpu = resources.CpuProbe(1, 1, 4.0, 2.0)
    wide = resources.plan_for(cpu, effective_batch=8, batch_size=4)
    small = resources.plan_for(cpu, effective_batch=8, batch_size=1)
    observed = []

    def loss(model, x, y, cfg, plan):
        observed.extend(x[:, 0].tolist())
        return y.float().mean()

    monkeypatch.setattr(engine, "loss_for", loss)
    rng = np.random.default_rng(9)
    first = engine.evaluate(model, data, model_cfg, cfg, wide, "cpu", rng)
    selected = observed.copy()
    observed.clear()
    second = engine.evaluate(model, data, model_cfg, cfg, small, "cpu", rng)
    assert selected == observed
    assert len(selected) == 8
    assert first == pytest.approx(second)
    assert model.training


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "100"])
def test_invalid_corpus_preparation_target(value):
    with pytest.raises(DataError, match="corpus_tokens"):
        DatasetConfig("org/data", corpus_tokens=value)


def test_training_sampling_is_configurable_and_validated():
    assert TrainConfig().sampling == "epoch"
    assert TrainConfig(sampling="random").sampling == "random"
    with pytest.raises(ConfigError, match="sampling"):
        TrainConfig(sampling="unknown")


def test_pretrain_corpus_target_is_separate_from_training_budget(tmp_path, monkeypatch):
    module = import_module("tritkit.pretrain")
    original = module.prepare
    targets = []

    def observe(cfg, root, vocab, target, block, seed):
        targets.append(target)
        return original(cfg, root, vocab, target, block, seed)

    path = tmp_path / "corpus.txt"
    path.write_text(
        "\n".join(f"Document {i} has unique text for training." for i in range(400)),
        encoding="utf-8",
    )
    monkeypatch.setattr(module, "prepare", observe)
    monkeypatch.setattr(module, "DEFAULT_CORPUS_TOKENS", 2000)
    monkeypatch.setattr(
        resources, "probe_cpu", lambda: resources.CpuProbe(1, 1, 4.0, 2.0)
    )
    monkeypatch.setattr(
        resources, "probe_gpu", lambda: resources.GpuProbe(available=False)
    )
    model = ModelConfig(d_model=16, n_heads=2, n_layers=1, block_size=4, vocab_size=300)
    train = TrainConfig(effective_batch=2, batch_size=2, ternary_group=16)
    common = dict(
        tokens=8,
        cache_dir=tmp_path / "cache",
        model=model,
        train=train,
        export=(),
    )
    default = pretrain(path, output=tmp_path / "default", **common)
    limited = pretrain(
        DatasetConfig(path, corpus_tokens=100),
        output=tmp_path / "limited",
        **common,
    )
    assert targets == [2000, 100]
    assert default.processed_tokens == limited.processed_tokens == 8
    assert limited.train_tokens < default.train_tokens


def test_tiny_holdout_warns_for_training_but_not_smoke():
    warn = import_module("tritkit.pretrain")._warn_small_holdout
    cfg = TrainConfig(effective_batch=8, batch_size=4, eval_batches=2)
    with pytest.warns(RuntimeWarning, match="val split has only 1"):
        warn({"val": 5, "test": 1000}, 4, cfg, 100_000)
    # A short pipeline smoke test is not a quality evaluation.
    warn({"val": 5, "test": 5}, 4, cfg, 32_000)
