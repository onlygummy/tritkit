"""Budget normalization, automatic corpus sizing, bounded held-out preparation."""

import json
from dataclasses import replace
from importlib import import_module

import pytest

from tritkit import (
    ConfigError,
    DataError,
    DatasetConfig,
    ModelConfig,
    QualityConfig,
    TrainConfig,
    estimate,
    pretrain,
)
from tritkit.budgets import parse_budget
from tritkit.data import corpus
from tritkit.training import engine, resources


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (20_000_000, 20_000_000),
        ("20M", 20_000_000),
        (" 20m ", 20_000_000),
        ("500K", 500_000),
        ("1.5M", 1_500_000),
        ("1B", 1_000_000_000),
        ("100", 100),
        ("0.001K", 1),
        ("1.000000001B", 1_000_000_001),
    ],
)
def test_budget_formats(value, expected):
    assert parse_budget(value, "tokens") == expected
    assert DatasetConfig("org/data", corpus_tokens=value).corpus_tokens == expected


@pytest.mark.parametrize(
    "value",
    [
        0,
        -1,
        True,
        False,
        1.5,
        float("nan"),
        "",
        "0M",
        "-1M",
        "1e6",
        "1.2345K",
        "0.000000001M",
        "20 MB",
        "20T",
        "1_000",
        "9" * 19,
        "1.0000000001B",
    ],
)
def test_invalid_budgets_fail_before_preparation(value):
    with pytest.raises(ConfigError, match="tokens"):
        pretrain("org/data", tokens=value)
    with pytest.raises(DataError, match="corpus_tokens"):
        DatasetConfig("org/data", corpus_tokens=value)
    with pytest.raises(ConfigError, match="parameters"):
        estimate(parameters=value)


def test_parameter_budgets_use_same_parser():
    assert estimate(parameters="10.5M") == estimate(parameters=10_500_000)
    assert estimate(parameters=" 10m ") == estimate(parameters=10_000_000)


@pytest.mark.parametrize(
    ("tokens", "override", "expected"),
    [
        ("20M", None, 20_000_000),
        (20_000_000, None, 20_000_000),
        ("500K", None, 1_000_000),
        (None, None, 1_000_000),
        ("20M", "1M", 1_000_000),
        ("1M", "20M", 20_000_000),
        (None, "20M", 20_000_000),
    ],
)
def test_auto_target_and_explicit_override(monkeypatch, tokens, override, expected):
    module = import_module("tritkit.pretrain")

    class ReachedPreparation(Exception):
        pass

    def observe(cfg, root, vocab, target, block, seed, **kwargs):
        assert target == expected
        if tokens == "20M" and override is None:
            assert kwargs["holdout_target"] >= 32 * block + 1
        raise ReachedPreparation

    monkeypatch.setattr(module, "prepare", observe)
    monkeypatch.setattr(resources, "probe_cpu", lambda: resources.CpuProbe(1, 1, 4, 2))
    with pytest.raises(ReachedPreparation):
        pretrain(DatasetConfig("org/data", corpus_tokens=override), tokens=tokens)


def test_holdout_planner_respects_evaluation_capacity():
    plan = import_module("tritkit.pretrain")._holdout_target
    train = TrainConfig()
    assert plan(train, 256, 20_000_000) == 8193
    assert plan(train, 256, 32_000) is None
    assert (
        plan(replace(train, quality=QualityConfig(enabled=False)), 256, 20_000_000)
        == 8193
    )
    assert (
        plan(
            replace(train, effective_batch=2, batch_size=2, eval_batches=1),
            256,
            20_000_000,
        )
        is None
    )
    assert (
        plan(
            replace(train, quality=QualityConfig(min_eval_windows=64)), 256, 20_000_000
        )
        == 64 * 256 + 1
    )


@pytest.mark.parametrize(
    "scenario", ["targets_met", "holdout_scan_limit", "source_exhausted"]
)
def test_preparation_aims_for_holdout_but_is_bounded(tmp_path, monkeypatch, scenario):
    monkeypatch.setattr(corpus, "prefix_size", lambda target: 1)
    # Byte BPE without merges makes document sizes predictable.
    docs = [("train", "a" * 100), ("val", "v" * 8), ("test", "t" * 8)]
    if scenario == "targets_met":
        docs += [("val", "v" * 32), ("test", "t" * 32)]
    elif scenario == "holdout_scan_limit":
        docs += [
            ("train", "b" * 100),
            ("val", "v" * 32),
            ("test", "t" * 32),
        ]
    info = corpus.build(tmp_path, iter(docs), 259, 90, 5, holdout_target=32)
    h = info["holdout_preparation"]
    assert h["stop_reason"] == scenario
    assert h["target_met"] is (scenario == "targets_met")
    assert min(info["tokens"].values()) >= 5
    if scenario == "holdout_scan_limit":
        assert info["records"]["val"] == info["records"]["test"] == 1
    if scenario == "source_exhausted":
        assert info["exhausted"]


def test_missing_hard_minimum_still_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(corpus, "prefix_size", lambda target: 1)
    with pytest.raises(DataError, match="Need at least"):
        corpus.build(
            tmp_path,
            iter([("train", "a" * 100), ("val", "v" * 8)]),
            259,
            90,
            5,
            holdout_target=32,
        )


def test_holdout_policy_cache_isolation_and_format_equivalence(tmp_path):
    path = tmp_path / "source.txt"
    path.write_text(
        "\n".join(
            f"Distinct training document {i} has useful text." for i in range(1500)
        ),
        encoding="utf-8",
    )
    args = (tmp_path / "cache", 300, 1000, 8, 42)
    legacy, _ = corpus.prepare(DatasetConfig(path), *args)
    improved, info = corpus.prepare(
        DatasetConfig(path, corpus_tokens="1K"), *args, holdout_target=129
    )
    same, same_info = corpus.prepare(
        DatasetConfig(path, corpus_tokens=1000), *args, holdout_target=129
    )
    assert legacy != improved == same
    assert json.loads(json.dumps(info, default=str)) == same_info
    assert info["holdout_preparation"]["target_tokens_per_split"] == 129


def test_shorthand_and_integer_resume_same_run(tmp_path, monkeypatch):
    module = import_module("tritkit.pretrain")
    monkeypatch.setattr(module, "DEFAULT_CORPUS_TOKENS", 1000)
    monkeypatch.setattr(resources, "probe_cpu", lambda: resources.CpuProbe(1, 1, 4, 2))
    monkeypatch.setattr(
        resources, "probe_gpu", lambda: resources.GpuProbe(available=False)
    )
    path = tmp_path / "source.txt"
    path.write_text(
        "\n".join(f"Distinct document {i} has enough useful text." for i in range(500)),
        encoding="utf-8",
    )
    common = dict(
        output=tmp_path / "run",
        cache_dir=tmp_path / "cache",
        model=ModelConfig(
            d_model=16, n_heads=2, n_layers=1, block_size=8, vocab_size=300
        ),
        train=TrainConfig(
            effective_batch=2, batch_size=2, ternary_group=16, eval_batches=1
        ),
        export=(),
    )
    reference = pretrain(
        path, tokens=32, **(common | {"output": tmp_path / "reference"})
    )
    original = engine.maybe_throttle

    def interrupt(plan, step, *args, **kwargs):
        if step == 2:
            raise KeyboardInterrupt
        return original(plan, step, *args, **kwargs)

    monkeypatch.setattr(engine, "maybe_throttle", interrupt)
    with pytest.raises(KeyboardInterrupt):
        pretrain(path, tokens="0.032K", **common)
    monkeypatch.setattr(engine, "maybe_throttle", original)
    second = pretrain(DatasetConfig(path, corpus_tokens="1K"), tokens=32, **common)
    assert reference.cache_dir == second.cache_dir
    assert reference.step == second.step == 2
    assert reference.processed_tokens == second.processed_tokens == 32
    assert second.val_loss == pytest.approx(reference.val_loss)
    events = [
        json.loads(line)
        for line in (second.output / "metrics.jsonl").read_text().splitlines()
    ]
    assert any(row["event"] == "resume" and row["step"] == 1 for row in events)
    report = json.loads(second.quality_report_path.read_text(encoding="utf-8"))
    assert report["corpus_preparation_target"] == 1000
    assert report["corpus_preparation_mode"] == "explicit"
    assert report["cached_corpus_target"] == 1000


def test_auto_corpus_pretrain_reaches_adaptive_holdout(tmp_path, monkeypatch):
    module = import_module("tritkit.pretrain")
    monkeypatch.setattr(module, "DEFAULT_CORPUS_TOKENS", 320)
    monkeypatch.setattr(resources, "probe_cpu", lambda: resources.CpuProbe(1, 1, 4, 2))
    monkeypatch.setattr(
        resources, "probe_gpu", lambda: resources.GpuProbe(available=False)
    )
    # Explicitly balance a tiny synthetic corpus using the same deterministic
    # document partition function, without moving examples between splits.
    buckets = {part: [] for part in corpus.PARTS}
    for part, text in corpus.documents(
        (
            {"text": f"Document {i} contains distinct useful content and detail."}
            for i in range(20000)
        ),
        DatasetConfig("unused"),
    ):
        if len(buckets[part]) < 20:
            buckets[part].append(text)
        if all(len(rows) == 20 for rows in buckets.values()):
            break
    assert all(len(rows) == 20 for rows in buckets.values())
    path = tmp_path / "source.txt"
    path.write_text(
        "\n".join(
            text
            for group in zip(*(buckets[p] for p in corpus.PARTS), strict=True)
            for text in group
        ),
        encoding="utf-8",
    )
    run = pretrain(
        path,
        tokens="0.32K",
        output=tmp_path / "output",
        cache_dir=tmp_path / "cache",
        model=ModelConfig(
            d_model=16, n_heads=2, n_layers=1, block_size=8, vocab_size=300
        ),
        train=TrainConfig(
            effective_batch=2,
            batch_size=2,
            ternary_group=16,
            eval_batches=2,
            quality=QualityConfig(
                min_steps=2, min_eval_windows=4, early_stopping=False
            ),
        ),
        export=(),
    )
    report = json.loads(run.quality_report_path.read_text(encoding="utf-8"))
    assert run.processed_tokens == 320
    assert run.val_tokens >= 33 and run.test_tokens >= 33
    assert report["corpus_preparation_target"] == 320
    assert report["corpus_preparation_mode"] == "auto"
    assert report["holdout_preparation"]["target_met"]
    assert report["adaptive_validation"]["active"]
