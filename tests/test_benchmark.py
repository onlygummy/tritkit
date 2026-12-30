import json
from types import SimpleNamespace

import pytest

import tritkit
from benchmarks import bench_train
from tritkit.training import metrics, resources


def test_benchmark_defaults_to_an_aligned_ternary_preset():
    args = bench_train.parse_args([])
    config = bench_train.build_config(args, "run")
    assert args.preset == "nano"
    assert config.model == tritkit.PRESETS["nano"]
    assert config.model.d_model % config.train.ternary_group == 0
    assert config.export == ()
    assert args.corpus_tokens is None
    shorthand = bench_train.parse_args(["--tokens", "20M", "--corpus-tokens", "5M"])
    assert shorthand.tokens == 20_000_000 and shorthand.corpus_tokens == 5_000_000

    invalid = bench_train.parse_args(["--d-model", "128"])
    with pytest.raises(tritkit.ConfigError, match="divisible by 256"):
        bench_train.build_config(invalid, "run")


def test_benchmark_reports_processed_not_requested_tokens(tmp_path):
    args = bench_train.parse_args(["--output", str(tmp_path), "--tokens", "32000"])
    config = bench_train.build_config(args, "run")
    journal = metrics.Metrics(config.output / "metrics.jsonl", tokens_per_step=8192)
    plan = resources.Plan(2, "cpu", 32, 1, "fp32", "below_normal")
    journal.record("start", 0, plan=plan)
    journal.record("train", 4, plan=plan, train_loss=2.0)
    result = SimpleNamespace(
        elapsed=2.0,
        step=4,
        best_step=3,
        mode="pretraining",
        params=123,
        val_loss=2.0,
        test_loss=3.0,
        train_records=80,
        val_records=2,
        train_tokens=32030,
        val_tokens=287,
        test_tokens=259,
        processed_tokens=32768,
        checkpoint=tmp_path / "checkpoint.safetensors",
    )
    sampler = SimpleNamespace(min_mib=100.0, max_mib=250.0)
    payload = bench_train.result_payload(args, config, result, None, 4.0, sampler)
    assert payload["processed_tokens"] == 32768
    assert payload["requested_training_tokens"] == 32000
    assert payload["tokens_per_training_second"] == 16384
    assert payload["tokens_per_wall_second"] == 8192
    assert payload["compute"]["device"] == "cpu"
    assert payload["compute"]["threads"] == 2
    assert payload["rss_max_mib"] == 250
    json.dumps(payload, allow_nan=False)
