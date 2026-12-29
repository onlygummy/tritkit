import json
from dataclasses import replace
from pathlib import Path

import pytest

from tritkit import DatasetConfig, ModelConfig, QualityConfig, TrainConfig, pretrain
from tritkit.data.corpus import AUDIT_KEYS, documents, noise_reason
from tritkit.errors import ConfigError
from tritkit.training import quality, resources


def test_quality_schedule_respects_budget_and_fixed_sample():
    q = QualityConfig()
    train = TrainConfig(max_steps=1000, quality=q)
    planned = quality.schedule(train, 200_000, 256)
    assert planned.eval_interval == 100
    assert 1 <= planned.eval_batches <= train.eval_batches
    assert quality.evaluation_windows(planned, 200_000, 256) >= q.min_eval_windows
    assert planned.max_steps == train.max_steps
    tiny = quality.schedule(train, 300, 256)
    assert tiny == train
    short = replace(train, max_steps=10)
    assert quality.schedule(short, 200_000, 256) == short


def test_quality_skips_small_or_short_validation_and_explicit_disable():
    train = TrainConfig(max_steps=500)
    for cfg, val, reason in (
        (train, 32, "insufficient_fixed_validation_windows"),
        (replace(train, max_steps=5), 100_000, "short_training_budget"),
        (
            replace(train, quality=QualityConfig(enabled=False)),
            100_000,
            "disabled_by_config",
        ),
    ):
        controller = quality.QualityController(cfg, val, 8)
        assert not controller.active and controller.reason == reason
        assert controller.observe(1, 5.0) is None
        assert controller.observe(200, 8.0) is None
        assert controller.multiplier == 1 and not controller.stopped


def test_quality_plateau_reduces_then_stops_and_resume_is_exact():
    q = QualityConfig(min_steps=2, min_eval_windows=2, patience=2, max_lr_reductions=1)
    cfg = TrainConfig(max_steps=20, effective_batch=2, batch_size=2, quality=q)
    controller = quality.QualityController(cfg, 65, 8)
    assert controller.active
    assert controller.observe(0, 0.1) is None  # baseline is never the plateau reference
    assert controller.state.best_reference is None
    assert controller.observe(1, 2.0) is None
    assert controller.observe(2, 1.8) is None
    assert controller.observe(3, 1.799) is None
    assert controller.observe(4, 1.79) is None  # meaningful improvement resets patience
    assert controller.observe(5, 1.79) is None
    assert controller.observe(6, 1.79) == "reduce_lr"
    assert controller.multiplier == 0.5
    restored = quality.QualityController(cfg, 65, 8, controller.snapshot())
    assert (
        restored.observe(6, 1.79) is None
    )  # same committed observation, not counted twice
    assert restored.observe(7, 1.79) is None
    assert restored.observe(8, 1.79) == "early_stop"
    assert restored.stopped and restored.multiplier == 0.5
    assert [r["action"] for r in restored.report()["decisions"]] == [
        "reduce_lr",
        "early_stop",
    ]


def test_no_early_stop_when_disabled_and_no_decision_after_budget():
    q = QualityConfig(
        min_steps=1,
        min_eval_windows=1,
        patience=1,
        max_lr_reductions=0,
        early_stopping=False,
    )
    controller = quality.QualityController(TrainConfig(max_steps=5, quality=q), 256, 8)
    controller.observe(1, 2.0)
    assert all(controller.observe(i, 2.0) is None for i in range(2, 6))
    assert not controller.stopped


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_steps": 0},
        {"min_eval_windows": 0},
        {"patience": 0},
        {"lr_factor": 1.0},
        {"min_delta": float("nan")},
        {"max_lr_reductions": -1},
    ],
)
def test_bad_quality_config(kwargs):
    with pytest.raises(ConfigError):
        QualityConfig(**kwargs)


def test_corpus_quality_audits_and_keeps_language_neutral_text():
    thai = "ภาษาไทยไม่ต้องมีช่องว่างระหว่างทุกคำ และเป็นข้อมูลที่ควรเก็บไว้"
    code = "def example():\n    return 'x'\n" + "-" * 100
    repeated = "ก" * 150
    control = "text with an embedded \x01 reserved marker"
    assert noise_reason(thai) is None and noise_reason(code) is None
    assert noise_reason(repeated) == "flagged_repetition"
    assert noise_reason(control) == "flagged_control"
    rows = [{"text": x} for x in (thai, thai, code, repeated, control, "")] + [{}]
    audit = dict.fromkeys(AUDIT_KEYS, 0)
    kept = list(documents(rows, DatasetConfig("unused"), audit))
    assert [text for _, text in kept] == [thai, code]
    assert audit["scanned"] == 7
    assert audit["duplicates"] == 1
    assert audit["quality_rejected"] == 2
    assert audit["flagged_control"] == audit["flagged_repetition"] == 1
    audited = dict.fromkeys(AUDIT_KEYS, 0)
    kept = list(
        documents(rows, DatasetConfig("unused", quality_filter="audit"), audited)
    )
    assert len(kept) == 4 and audited["quality_rejected"] == 0


def test_pretrain_quality_report_is_measured_and_short_run_keeps_budget(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(resources, "probe_cpu", lambda: resources.CpuProbe(1, 1, 8, 4))
    monkeypatch.setattr(
        resources, "probe_gpu", lambda: resources.GpuProbe(available=False)
    )
    result = pretrain(
        Path(__file__).parent.parent / "example" / "smoke-corpus.txt",
        tokens=32,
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
    report = json.loads(result.quality_report_path.read_text(encoding="utf-8"))
    assert report["processed_tokens"] == result.processed_tokens == 32
    assert report["planned_steps"] == report["completed_steps"] == 2
    assert report["stop_reason"] == result.stop_reason == "budget_completed"
    assert report["adaptive_validation"]["reason"] == "short_training_budget"
    assert report["exported_test_loss"] == result.test_loss
    assert report["exported_validation_loss"] == result.val_loss
    assert report["initial_validation_loss"] is not None
    assert report["validation_loss_improvement"] == pytest.approx(
        report["initial_validation_loss"] - result.val_loss
    )
    assert report["tokenizer"]["fitted_vocab"] > 0
    assert report["tokenizer"]["splits"]["train"]["bytes_per_token"] > 0
    assert report["data_audit"]["scanned"] >= report["corpus_records"]["train"]


def test_corpus_quality_filter_cache_isolated_and_audited(tmp_path):
    from tritkit.data.corpus import prepare

    path = tmp_path / "source.txt"
    path.write_text(
        "\n".join(f"Document {i} is distinct training text." for i in range(500))
        + "\n"
        + "ก" * 150
        + "\n",
        encoding="utf-8",
    )
    args = (tmp_path / "cache", 300, 1000, 8, 42)
    filtered, filtered_info = prepare(DatasetConfig(path), *args)
    audited, audited_info = prepare(DatasetConfig(path, quality_filter="audit"), *args)
    assert filtered != audited
    assert filtered_info["data_quality"]["quality_rejected"] == 1
    assert audited_info["data_quality"]["quality_rejected"] == 0
    assert audited_info["data_quality"]["flagged_repetition"] == 1
    assert prepare(DatasetConfig(path), *args)[0] == filtered
