"""Pretraining scheduled from the prepared train corpus."""

import json
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from shutil import copyfile
from tempfile import mkdtemp

from .config import Config, ModelConfig, TrainConfig
from .data.corpus import DatasetConfig, digest, prepare, shard_paths
from .data.tokenizer import BPETokenizer
from .errors import ConfigError, DataError
from .presets import estimate
from .training import resources
from .training.identity import fingerprint
from .training.quality import quality_report, schedule

DEFAULT_CORPUS_TOKENS = 1_000_000


@dataclass(frozen=True)
class RunResult:
    """What one finished call to `pretrain()` produced.

    Attributes:
        mode: Training mode.
        output: Run directory.
        checkpoint: Serialized selected checkpoint.
        exports: Export paths keyed by format.
        step: Successfully completed optimizer updates.
        val_loss: Validation loss on the serialized selected checkpoint.
        params: Actual parameter count using the fitted vocabulary.
        train_records: Accepted training documents.
        val_records: Accepted validation documents.
        train_tokens: Prepared training tokens.
        processed_tokens: Actual tokens processed during completed updates.
        val_tokens: Prepared validation tokens.
        elapsed: Training elapsed seconds.
        test_loss: Held-out test loss on the selected checkpoint.
        test_tokens: Prepared test tokens.
        cache_dir: Prepared corpus directory.
        best_step: Update selected during training.
        best_val_loss: Validation loss used for selection during training.
        final_val_loss: Validation loss at the final update.
        stop_reason: Why training finished.
        quality_report_path: Path to the JSON quality report.
        planned_steps: Scheduled optimizer updates before adaptive stopping.
    """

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
    processed_tokens: int
    val_tokens: int
    elapsed: float
    test_loss: float
    test_tokens: int = 0
    cache_dir: Path | None = None
    best_step: int = 0
    best_val_loss: float = float("nan")
    final_val_loss: float = float("nan")
    stop_reason: str = "budget_completed"
    quality_report_path: Path | None = None
    planned_steps: int = 0

    @property
    def completed_step(self) -> int:
        """Number of successfully completed optimizer updates."""
        return self.step

    @property
    def exported_val_loss(self) -> float:
        """Validation loss measured on the serialized checkpoint itself."""
        return self.val_loss

    @property
    def gguf_path(self) -> Path | None:
        """The exported ternary GGUF, if export was enabled."""
        return self.exports.get("ternary")


def pretrain(
    dataset: str | Path | DatasetConfig,
    *,
    tokens: int | None = None,
    parameters: int | str | None = None,
    model: str | ModelConfig | None = None,
    train: TrainConfig | None = None,
    output: str | Path | None = None,
    cache_dir: str | Path = ".cache/tritkit",
    export: tuple[str, ...] = ("ternary",),
) -> RunResult:
    """Pretrain on a local corpus or Hub ID and export a ternary GGUF.

    Args:
        dataset: Local path, Hub dataset ID, or explicit dataset settings.
        tokens: Processed train-token budget, rounded up to a whole update.
            None uses the prepared train-corpus size; early stopping can
            finish below the rounded budget.
        parameters: Parameter budget (e.g. "10M"), exclusive with model.
        model: Preset name or custom model shape; defaults to nano.
        train: Explicit training settings, or None for automatic planning.
        output: Stable run directory for resume; None creates a fresh run.
        cache_dir: Root for prepared corpus caches.
        export: Output formats. Use an empty tuple for checkpoint only.

    Returns:
        The selected checkpoint, metrics, paths and completed update counts.

    Raises:
        ConfigError: Incompatible settings or export shape.
        DataError: Input preparation fails.
        OutOfMemoryError: Memory recovery cannot continue training.
    """

    if tokens is not None and (type(tokens) is not int or tokens < 1):
        raise ConfigError("tokens must be a positive integer")
    auto_train = train is None
    model, train = training_plan(model, parameters, train)
    if not 259 <= model.vocab_size <= 65536:
        raise ConfigError("byte BPE requires vocab_size between 259 and 65536")
    cfg = Config(
        model=model,
        train=train,
        output=Path(output) if output is not None else Path("runs"),
        export=export,
    )
    if cfg.export and (model.d_model % 256 or train.ternary_group != 256):
        raise ConfigError(
            "TQ1_0 export needs a width divisible by 256 and ternary_group=256"
        )
    cpu = resources.probe_cpu()
    resources.apply_env(
        resources.plan_for(
            cpu,
            None,
            effective_batch=train.effective_batch,
            batch_size=train.batch_size,
        )
    )
    source = dataset if isinstance(dataset, DatasetConfig) else DatasetConfig(dataset)
    corpus_target = (
        DEFAULT_CORPUS_TOKENS if source.corpus_tokens is None else source.corpus_tokens
    )
    try:
        folder, info = prepare(
            source,
            Path(cache_dir),
            model.vocab_size,
            corpus_target,
            model.block_size,
            train.seed,
        )
    except (OSError, ValueError) as exc:
        raise DataError(f"Cannot prepare {source.source}: {exc}") from exc
    counts, records = info["tokens"], info["records"]
    update = train.effective_batch * model.block_size
    training_tokens = counts["train"] if tokens is None else tokens
    steps = (training_tokens + update - 1) // update
    cfg = replace(
        cfg,
        train=replace(
            train,
            max_steps=steps,
            warmup_steps=min(train.warmup_steps, steps // 50),
            eval_batches=min(
                train.eval_batches,
                max(1, steps // 10),
            ),
        ),
    )
    cfg = replace(cfg, train=schedule(cfg.train, counts["val"], model.block_size))
    _warn_small_holdout(counts, model.block_size, cfg.train, training_tokens)
    cfg.output.mkdir(parents=True, exist_ok=True)
    if output is None:
        cfg = replace(
            cfg, output=Path(mkdtemp(prefix="run-", dir=cfg.output)).resolve()
        )

    checkpoint = cfg.output / "checkpoint.safetensors"
    tokenizer_path = cfg.output / "tokenizer.json"
    tokenizer = BPETokenizer.load(folder / "tokenizer.json")
    print(
        f"pretraining: {steps:,} updates × {update:,} tokens = {steps * update:,} training tokens | corpus {counts}"
    )
    chosen = "pretraining"
    corpus_sha = digest(folder / "manifest.json")
    output_dir = cfg.output
    fingerprint_value = fingerprint(chosen, cfg, corpus_sha, tokenizer)

    # The GPU probe imports torch; it runs after apply_env above.
    gpu = resources.probe_gpu()
    model_cfg = replace(cfg.model, vocab_size=tokenizer.vocab_size)
    plan = resources.plan_for(
        cpu,
        gpu,
        effective_batch=cfg.train.effective_batch,
        batch_size=cfg.train.batch_size,
        model_cfg=model_cfg,
        train_cfg=cfg.train,
        gpu_batch_size=cfg.train.effective_batch if auto_train else None,
    )
    resources.apply_torch(plan)

    from .data import batching
    from .training import loop

    def stream(part):
        return batching.TokenShards(shard_paths(folder, part, counts[part]))

    outcome = loop.fit(
        model_cfg=model_cfg,
        cfg=cfg.train,
        plan=plan,
        tokenizer=tokenizer,
        train_data=stream("train"),
        val_data=stream("val"),
        test_data=stream("test"),
        checkpoint_path=checkpoint,
        best_path=output_dir / "best.safetensors",
        resume_path=output_dir / "resume.safetensors",
        fingerprint=fingerprint_value,
        device=plan.device,
        mode=chosen,
    )

    copyfile(folder / "tokenizer.json", tokenizer_path)
    exports: dict[str, Path] = {}
    if cfg.export:
        from . import export as export_mod

        exports = export_mod.write_exports(
            cfg.export,
            checkpoint_path=checkpoint,
            output_dir=output_dir,
        )

    processed_tokens = outcome.step * update
    print(
        f"Token totals | train corpus {counts['train']:,} | validation {counts['val']:,} "
        f"| test {counts['test']:,} | processed during training {processed_tokens:,} "
        f"across {outcome.step:,} updates"
    )
    assert outcome.test_loss is not None
    report_path = output_dir / "quality_report.json"
    report = quality_report(
        corpus=info,
        params=outcome.params,
        planned_steps=steps,
        completed_steps=outcome.step,
        processed_tokens=processed_tokens,
        max_processed_tokens=steps * update,
        best_step=outcome.best_step,
        selection_val=outcome.best_val_loss,
        exported_val=outcome.val_loss,
        final_val=outcome.final_val_loss,
        test_loss=outcome.test_loss,
        controller=outcome.quality,
        stop_reason=outcome.stop_reason,
    )
    temporary_report = report_path.with_suffix(".json.tmp")
    try:
        temporary_report.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        temporary_report.replace(report_path)
    finally:
        temporary_report.unlink(missing_ok=True)
    print(f"quality report {report_path.name} | {outcome.stop_reason}")
    return RunResult(
        mode=chosen,
        output=output_dir,
        checkpoint=checkpoint,
        exports=exports,
        step=outcome.step,
        val_loss=outcome.val_loss,
        params=outcome.params,
        train_records=records["train"],
        val_records=records["val"],
        train_tokens=counts["train"],
        processed_tokens=processed_tokens,
        val_tokens=counts["val"],
        test_tokens=counts["test"],
        test_loss=outcome.test_loss,
        cache_dir=folder,
        elapsed=outcome.elapsed,
        best_step=outcome.best_step,
        best_val_loss=outcome.best_val_loss,
        final_val_loss=outcome.final_val_loss,
        stop_reason=outcome.stop_reason,
        quality_report_path=report_path,
        planned_steps=steps,
    )


def training_plan(model, parameters, train):
    auto = train is None
    train = train or TrainConfig(seed=42)
    model = estimate(model, parameters=parameters, train=train).model
    if auto:
        # Keep a microbatch near nano's activation footprint.
        micro = train.batch_size
        while (
            micro > 1
            and micro * model.block_size * model.d_model * model.n_layers
            > 32 * 256 * 128 * 4
        ):
            micro //= 2
        train = replace(train, batch_size=micro)
    return model, train


def _warn_small_holdout(
    counts, block_size: int, train: TrainConfig, tokens: int
) -> None:
    """Don't treat a tiny smoke-test holdout as a reliable quality measure."""
    if tokens < 100_000:
        return
    from .data.batching import full_windows

    recommended = min(32, train.eval_batches * train.effective_batch)
    for part in ("val", "test"):
        windows = full_windows(counts[part], block_size)
        if windows < recommended:
            warnings.warn(
                f"{part} split has only {windows} complete evaluation windows "
                f"({counts[part]:,} tokens); aim for at least {recommended} "
                "windows before judging model quality.",
                RuntimeWarning,
                stacklevel=3,
            )
