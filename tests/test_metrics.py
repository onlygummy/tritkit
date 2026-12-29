import json

import pytest

from tritkit.training import metrics, resources

CPU_PLAN = resources.Plan(
    threads=2,
    device="cpu",
    batch_size=3,
    grad_accum=8,
    dtype="fp32",
    priority="below_normal",
)


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_metrics_records_complete_updates_and_finite_values(tmp_path, monkeypatch):
    monkeypatch.setattr(resources, "process_rss_gb", lambda: 0.6)
    monkeypatch.setattr(resources, "available_ram_gb", lambda: 9.0)
    moments = iter([0.0, 0.0, 2.0, 3.0])
    path = tmp_path / "metrics.jsonl"
    journal = metrics.Metrics(path, tokens_per_step=24 * 8, clock=lambda: next(moments))
    journal.record("start", 0, plan=CPU_PLAN)
    journal.record("train", 1, plan=CPU_PLAN, train_loss=2.0, lr=1e-4)
    journal.record("validation", 1, plan=CPU_PLAN, val_loss=1000.0, lr=float("nan"))

    start, train, val = rows(path)
    assert start["processed_tokens"] == 0
    assert start["tokens_per_second"] is None
    assert train["processed_tokens"] == 192
    assert train["tokens_per_second"] == pytest.approx(96.0)
    assert train["loss"] == 2.0
    assert train["perplexity"] == pytest.approx(7.389056)
    assert train["learning_rate"] == 1e-4
    assert train["ram_rss_gb"] == 0.6
    assert train["ram_available_gb"] == 9.0
    assert train["vram_allocated_bytes"] is None
    assert train["effective_batch"] == 24
    assert val["val_loss"] == 1000.0
    assert val["perplexity"] is None  # Overflow does not inject Infinity into JSON.
    assert val["learning_rate"] is None
    assert "NaN" not in path.read_text()
    assert "Infinity" not in path.read_text()


def test_resume_discards_uncommitted_metrics_and_tolerates_torn_line(tmp_path):
    path = tmp_path / "metrics.jsonl"
    first = metrics.Metrics(path, tokens_per_step=16)
    first.record("train", 1, plan=CPU_PLAN, train_loss=1.0)
    first.record("checkpoint", 1, plan=CPU_PLAN, checkpoint_step=1)
    first.record("train", 2, plan=CPU_PLAN, train_loss=0.1)
    with path.open("a", encoding="utf-8") as file:
        file.write('{"step": 3, "train_loss":')

    moments = iter([0.0, 0.0, 2.0])
    resumed = metrics.Metrics(
        path, tokens_per_step=16, resume_step=1, clock=lambda: next(moments)
    )
    resumed.record("resume", 1, plan=CPU_PLAN)
    resumed.record("train", 2, plan=CPU_PLAN, train_loss=0.9)

    entries = rows(path)
    assert [(r["event"], r["step"]) for r in entries] == [
        ("train", 1),
        ("checkpoint", 1),
        ("resume", 1),
        ("train", 2),
    ]
    assert entries[-1]["checkpoint_step"] == 1
    assert entries[-1]["train_loss"] == 0.9
    assert entries[-1]["processed_tokens"] == 32
    # Training throughput only counts the update after this process resumed.
    assert entries[-1]["tokens_per_second"] == pytest.approx(8.0)


def test_fresh_run_replaces_stale_journal(tmp_path):
    path = tmp_path / "metrics.jsonl"
    path.write_text('{"step": 5}\n')
    metrics.Metrics(path, tokens_per_step=16)
    assert path.read_text() == ""


def test_cuda_metrics_use_device_memory_counters(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (100, 1000))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 200)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 300)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 400)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device: 500)
    measured = metrics._vram("cuda")
    assert measured == {
        "vram_allocated_bytes": 200,
        "vram_reserved_bytes": 300,
        "vram_peak_allocated_bytes": 400,
        "vram_peak_reserved_bytes": 500,
        "vram_free_bytes": 100,
        "vram_total_bytes": 1000,
    }


def test_metrics_io_failure_warns_instead_of_stopping_training(tmp_path):
    bad_parent = tmp_path / "not-a-directory"
    bad_parent.write_text("not a directory")
    with pytest.warns(RuntimeWarning, match="Training metrics disabled"):
        journal = metrics.Metrics(bad_parent / "metrics.jsonl", tokens_per_step=16)
    journal.record("train", 1, plan=CPU_PLAN)


def test_pretrain_writes_metrics_for_actual_updates_and_checkpoint(
    tmp_path, monkeypatch
):
    from pathlib import Path

    from tritkit import ModelConfig, TrainConfig, pretrain
    from tritkit.training import checkpoint

    # Short CPU run independent of physical accelerator access.
    monkeypatch.setattr(
        resources, "probe_gpu", lambda: resources.GpuProbe(available=False)
    )
    monkeypatch.setattr(
        resources, "probe_cpu", lambda: resources.CpuProbe(1, 1, 8.0, 4.0)
    )
    corpus = Path(__file__).parent.parent / "example" / "smoke-corpus.txt"
    result = pretrain(
        corpus,
        tokens=32,
        output=tmp_path / "run",
        cache_dir=tmp_path / "cache",
        model=ModelConfig(
            d_model=16, n_heads=2, n_layers=1, block_size=8, vocab_size=300
        ),
        train=TrainConfig(
            effective_batch=2,
            batch_size=2,
            ternary_group=16,
            eval_batches=1,
            eval_interval=1,
            checkpoint_interval=1,
        ),
        export=(),
    )
    entries = rows(result.output / "metrics.jsonl")
    updates = [record for record in entries if record["event"] == "train"]
    assert [record["step"] for record in updates] == [1, 2]
    assert [record["processed_tokens"] for record in updates] == [16, 32]
    assert all(record["learning_rate"] is not None for record in updates)
    assert all(record["tokens_per_second"] > 0 for record in updates)
    selected = int(checkpoint.metadata(result.checkpoint)["llm.step"])
    assert entries[-1]["event"] == "test"
    assert entries[-1]["checkpoint_step"] == selected
    assert entries[-1]["processed_tokens"] == result.processed_tokens
    assert entries[-1]["test_loss"] == pytest.approx(result.test_loss)
