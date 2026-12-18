import importlib
import json
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

import tritkit
from tritkit.config import Config, ModelConfig, TrainConfig
from tritkit.data.fields import FieldMapping
from tritkit.data.tokenizer import CharTokenizer
from tritkit.errors import DataError, DetectionError
from tritkit.training import checkpoint
from tritkit.training.identity import fingerprint

run_mod = importlib.import_module("tritkit.run")


def tiny_config(output: Path, **train_overrides) -> Config:
    model = ModelConfig(
        d_model=16, n_heads=2, n_layers=1, block_size=8, dropout=0.0,
        vocab_size=300,
    )
    kwargs = dict(
        effective_batch=2, batch_size=2, lr=1e-2, warmup_steps=1,
        max_steps=1, eval_interval=1, eval_batches=1, checkpoint_interval=1,
        seed=0, ce_chunk=8, quantize=True, ternary_group=16,
    )
    kwargs.update(train_overrides)
    return Config(
        model=model, train=TrainConfig(**kwargs), output=output, export=(),
    )


def instruction_rows() -> list[dict]:
    return [
        {"question": "What is two plus two?",
         "answer": "Two plus two equals four, every time.",
         "split": "train"},
        {"question": "Name a primary colour.",
         "answer": "Red, blue and yellow are primary colours.",
         "split": "train"},
        {"question": "What does the sun do?",
         "answer": "The sun rises in the east and sets in the west.",
         "split": "train"},
        {"question": "How many days are in a week?",
         "answer": "There are seven days in a standard week.",
         "split": "val"},
    ]


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    return path


def test_run_end_to_end_with_a_single_detected_mode(tmp_path, capsys):
    path = write_jsonl(tmp_path / "train.jsonl", instruction_rows())
    cfg = tiny_config(tmp_path / "runs")

    result = tritkit.run(path, config=cfg)

    out = capsys.readouterr().out
    assert "mode instruction" in out
    assert "records: usable 4 | train 3 | val 1" in out
    assert "compute cpu" in out
    assert "tokens/step" in out
    assert f"output {cfg.output}" in out
    assert "done" in out
    assert result.mode == "instruction"
    assert result.output == cfg.output
    assert result.checkpoint == cfg.output / "checkpoint.safetensors"
    assert result.checkpoint.exists()
    assert result.exports == {}
    assert result.step == 1
    assert math.isfinite(result.val_loss)
    assert result.params > 0
    assert result.train_records == 3 and result.val_records == 1
    assert result.train_tokens > 0 and result.val_tokens > 0
    assert (cfg.output / "train_mask.bin").exists()
    assert (cfg.output / "tokenizer.json").exists()

    loaded = checkpoint.load(result.checkpoint)
    assert loaded.step == 1
    assert loaded.mode == "instruction"
    assert loaded.model_config.vocab_size == loaded.model.wte.weight.shape[0]
    assert checkpoint.metadata(result.checkpoint)["llm.mode"] == "instruction"

    answer = tritkit.generate(
        result.checkpoint, "What is two plus two?", max_new_tokens=1
    )
    assert isinstance(answer, str)


def test_run_chooses_among_comparable_modes_automatically(tmp_path):
    rows = [{"text": "a long piece of prose " * 4}] * 4 + instruction_rows()
    path = write_jsonl(tmp_path / "mixed.jsonl", rows)
    cfg = tiny_config(tmp_path / "runs")

    result = tritkit.run(path, config=cfg)

    assert result.mode == "instruction"
    assert result.checkpoint.exists()
    assert checkpoint.metadata(result.checkpoint)["llm.mode"] == "instruction"


def test_no_usable_records_raise_data_error_before_writing(tmp_path):
    path = write_jsonl(tmp_path / "tiny.jsonl", [
        {"question": "Q?", "answer": "short"},
    ])
    cfg = tiny_config(tmp_path / "runs")

    with pytest.raises(DataError) as caught:
        tritkit.run(path, config=cfg)
    assert "short answers (< 15 chars)" in str(caught.value)
    assert not cfg.output.exists()


def test_no_supported_mode_raises_detection_error_before_writing(tmp_path):
    path = write_jsonl(tmp_path / "unknown.jsonl", [{"nothing": "here"}])
    cfg = tiny_config(tmp_path / "runs")

    with pytest.raises(DetectionError) as caught:
        tritkit.run(path, config=cfg)

    assert "no supported training mode" in str(caught.value)
    assert not cfg.output.exists()


def test_resolve_config_applies_common_overrides():
    cfg = Config(
        model=ModelConfig(d_model=32, n_heads=2),
        train=TrainConfig(max_steps=5, seed=1),
        output=Path("old"),
        export=(),
    )
    mapping = FieldMapping(question="problem", answer="solution")
    resolved = run_mod._resolve_config(
        cfg, output="new", max_steps=9, seed=4, export=["gguf"],
        fields=mapping,
    )
    assert resolved.output == Path("new")
    assert resolved.train.max_steps == 9
    assert resolved.train.seed == 4
    assert resolved.export == ("gguf",)
    assert resolved.fields == mapping
    assert resolved.model is cfg.model
    # The original config object is untouched.
    assert cfg.output == Path("old")
    assert cfg.train.max_steps == 5

    default = run_mod._resolve_config(
        None, output=None, max_steps=None, seed=None, export=None,
    )
    assert default == Config()


def test_progress_toggle_does_not_change_the_resume_fingerprint():
    tokenizer = CharTokenizer(["a", "b"])
    cfg = Config(train=TrainConfig(progress=True))
    quiet = replace(cfg, train=replace(cfg.train, progress=False))
    assert fingerprint("instruction", cfg, "corpus", tokenizer) == \
        fingerprint("instruction", quiet, "corpus", tokenizer)


@pytest.mark.parametrize("where", ["config", "argument"])
def test_run_remaps_source_columns_with_field_mapping(tmp_path, where):
    rows = [
        {"problem": row["question"], "solution": row["answer"],
         "split": row["split"]}
        for row in instruction_rows()
    ]
    path = write_jsonl(tmp_path / "mapped.jsonl", rows)
    mapping = FieldMapping(question="problem", answer="solution")
    cfg = tiny_config(tmp_path / "runs")
    if where == "config":
        cfg = replace(cfg, fields=mapping)
        result = tritkit.run(path, config=cfg)
    else:
        result = tritkit.run(path, config=cfg, fields=mapping)

    assert result.mode == "instruction"
    assert result.checkpoint.exists()
    assert result.train_records == 3 and result.val_records == 1


def test_run_writes_gguf_export_when_requested(tmp_path):
    path = write_jsonl(tmp_path / "train.jsonl", instruction_rows())
    cfg = replace(tiny_config(tmp_path / "runs"), export=("gguf",))

    result = tritkit.run(path, config=cfg)

    target = cfg.output / "checkpoint.gguf"
    assert result.exports == {"gguf": target}
    assert target.exists()


def test_public_api_import_does_not_load_torch():
    code = (
        "import sys, tritkit; "
        "print('torch' in sys.modules, tritkit.__version__)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, timeout=60,
        cwd=Path(__file__).resolve().parents[1],
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False 0.1.0"
