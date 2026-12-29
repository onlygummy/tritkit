"""The public entry point: detect, choose a mode, prepare, train, export.

`run()` is the one call most users need. It reads a JSONL or Parquet file
(or a directory of them, `./data` by default), detects which training modes
the records support, chooses the most specific well-supported mode
automatically, prepares the token arrays, trains or resumes a matching run,
and writes the checkpoint plus any requested exports.

Common settings are keyword arguments; the full model and training settings
are the config dataclasses, built in code.
"""

from __future__ import annotations

import hashlib
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from .config import Config
from .data.detect import ACCEPTED_SHAPES, detect_records
from .data.examples import extract_examples
from .data.fields import FieldMapping
from .data.records import load_records
from .errors import DataError, DetectionError
from .training import resources
from .training.identity import fingerprint
from .training.reporting import dropped_details


@dataclass(frozen=True)
class RunResult:
    """What one finished call to `run()` produced."""

    mode: str
    output: Path
    checkpoint: Path
    exports: dict[str, Path]
    step: int
    val_loss: float
    params: int
    train_records: int
    val_records: int
    train_tokens: int
    val_tokens: int
    elapsed: float
    test_tokens: int = 0
    cache_dir: Path | None = None


@dataclass(frozen=True)
class _Paths:
    output: Path
    tokenizer: Path
    train_bin: Path
    val_bin: Path
    train_mask: Path
    val_mask: Path
    checkpoint: Path
    best: Path
    resume: Path


def _paths(output: Path) -> _Paths:
    return _Paths(
        output=output,
        tokenizer=output / "tokenizer.json",
        train_bin=output / "train.bin",
        val_bin=output / "val.bin",
        train_mask=output / "train_mask.bin",
        val_mask=output / "val_mask.bin",
        checkpoint=output / "checkpoint.safetensors",
        best=output / "best.safetensors",
        resume=output / "resume.safetensors",
    )


def _resolve_config(
    config: Config | None,
    *,
    output: str | Path | None,
    max_steps: int | None,
    seed: int | None,
    export: Sequence[str] | None,
    fields: FieldMapping | None = None,
) -> Config:
    cfg = config or Config()
    changes: dict = {}
    if output is not None:
        changes["output"] = Path(output)
    if export is not None:
        changes["export"] = tuple(export)
    if fields is not None:
        changes["fields"] = fields
    train_changes: dict = {}
    if max_steps is not None:
        train_changes["max_steps"] = max_steps
    if seed is not None:
        train_changes["seed"] = seed
    if train_changes:
        changes["train"] = replace(cfg.train, **train_changes)
    return replace(cfg, **changes) if changes else cfg


def run(
    data: str | Path | None = None,
    *,
    config: Config | None = None,
    output: str | Path | None = None,
    max_steps: int | None = None,
    seed: int | None = None,
    export: Sequence[str] | None = None,
    fields: FieldMapping | None = None,
) -> RunResult:
    """Train a small ternary language model from your own records.

    `data` is a `.jsonl` or `.parquet` file, or a directory of them (the
    default is `./data`). Detected mode counts select the training mode
    automatically; `RunResult.mode` reports the selected mode. `fields`
    optionally maps non-standard source columns to canonical record fields.
    Common knobs are keyword arguments; everything else lives in `config`.
    """
    cfg = _resolve_config(
        config, output=output, max_steps=max_steps, seed=seed, export=export,
        fields=fields,
    )

    # Thread policy before torch is imported: torch sizes its BLAS pools at
    # import time. probe_cpu uses psutil only, so it is safe here.
    cpu = resources.probe_cpu()
    env_plan = resources.plan_for(
        cpu, None,
        effective_batch=cfg.train.effective_batch,
        batch_size=cfg.train.batch_size,
    )
    resources.apply_env(env_plan)

    source = Path(data) if data is not None else Path("data")
    records = cfg.fields.apply(load_records(source))
    detection = detect_records(records)
    print(detection.describe())
    chosen = detection.primary_mode
    if chosen is None:
        raise DetectionError(
            "no supported training mode found; detected "
            f"{detection.describe()}. Accepted shapes: {ACCEPTED_SHAPES}"
        )
    print(f"mode {chosen}")

    examples, dropped, skipped = extract_examples(records, chosen)
    if not examples:
        details = dropped_details(dropped, chosen)
        dropped_text = ", ".join(details) if details else "none"
        raise DataError(
            f"no usable records for mode {chosen!r} "
            f"(dropped: {dropped_text}; skipped {skipped} records that do not "
            "match the mode)"
        )
    train_records = sum(1 for example in examples if example.split == "train")
    val_records = sum(1 for example in examples if example.split == "val")
    detail = [
        f"usable {len(examples)}",
        f"train {train_records}",
        f"val {val_records}",
    ]
    if skipped:
        detail.append(f"skipped {skipped} non-matching")
    drops = dropped_details(dropped, chosen)
    if drops:
        detail.append("dropped " + ", ".join(drops))
    print("records: " + " | ".join(detail))

    output_dir = cfg.output
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = _paths(output_dir)

    from .data import streams

    prepared = streams.prepare_streams(
        examples, chosen,
        vocab_size=cfg.model.vocab_size,
        output_dir=output_dir,
    )
    if prepared.dropped_val_chars:
        print(
            f"warning: {prepared.dropped_val_chars} character(s) seen only "
            "in validation were dropped",
            file=sys.stderr,
        )
    token_line = (
        f"tokens: train {prepared.train_tokens:,} | "
        f"val {prepared.val_tokens:,}"
    )
    if prepared.train_loss_tokens is not None:
        token_line += (
            f" | loss "
            f"{prepared.train_loss_tokens:,}/{prepared.val_loss_tokens:,}"
        )
    print(token_line)

    corpus_sha = hashlib.sha256(
        "|".join(example.id for example in examples).encode("utf-8")
    ).hexdigest()
    return _fit(cfg, cpu, paths, prepared, chosen, corpus_sha, train_records, val_records)


def _fit(cfg, cpu, paths, prepared, chosen, corpus_sha, train_records, val_records,
         *, sharded=False):
    output_dir = cfg.output
    fingerprint_value = fingerprint(
        chosen, cfg, corpus_sha, prepared.tokenizer
    )

    # The GPU probe imports torch; it runs after apply_env above.
    gpu = resources.probe_gpu()
    plan = resources.plan_for(
        cpu, gpu,
        effective_batch=cfg.train.effective_batch,
        batch_size=cfg.train.batch_size,
    )
    resources.apply_torch(plan)

    from .data import batching
    from .training import loop

    model_cfg = replace(cfg.model, vocab_size=prepared.tokenizer.vocab_size)
    def tokens(path, count):
        if not sharded:
            return batching.load_tokens(path)
        from .data.corpus import shard_paths
        return batching.TokenShards(shard_paths(path.parent, path.stem, count))

    outcome = loop.fit(
        model_cfg=model_cfg,
        cfg=cfg.train,
        plan=plan,
        tokenizer=prepared.tokenizer,
        train_data=tokens(paths.train_bin, prepared.train_tokens),
        val_data=tokens(paths.val_bin, prepared.val_tokens),
        train_mask=batching.load_mask(paths.train_mask) if chosen != "pretraining" else None,
        val_mask=batching.load_mask(paths.val_mask) if chosen != "pretraining" else None,
        checkpoint_path=paths.checkpoint,
        best_path=paths.best,
        resume_path=paths.resume,
        fingerprint=fingerprint_value,
        device=plan.device,
        mode=chosen,
    )

    exports: dict[str, Path] = {}
    if cfg.export:
        from . import export as export_mod

        exports = export_mod.write_exports(
            cfg.export, checkpoint_path=paths.checkpoint, output_dir=output_dir,
        )

    return RunResult(
        mode=chosen,
        output=output_dir,
        checkpoint=paths.checkpoint,
        exports=exports,
        step=outcome.step,
        val_loss=outcome.val_loss,
        params=outcome.params,
        train_records=train_records,
        val_records=val_records,
        train_tokens=prepared.train_tokens,
        val_tokens=prepared.val_tokens,
        elapsed=outcome.elapsed,
    )
