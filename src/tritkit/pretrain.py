"""Pretraining scheduled from the prepared train corpus."""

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

DEFAULT_CORPUS_TOKENS = 1_000_000


@dataclass(frozen=True)
class RunResult:
    """What one finished call to `pretrain()` produced."""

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
    """Pretrain on a local corpus or Hub ID and export a ternary GGUF."""

    if tokens is not None and (type(tokens) is not int or tokens < 1):
        raise ConfigError("tokens must be a positive integer")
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
    try:
        folder, info = prepare(
            source,
            Path(cache_dir),
            model.vocab_size,
            DEFAULT_CORPUS_TOKENS,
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
                max(1, steps * train.effective_batch // (10 * train.batch_size)),
            ),
        ),
    )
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
    plan = resources.plan_for(
        cpu,
        gpu,
        effective_batch=cfg.train.effective_batch,
        batch_size=cfg.train.batch_size,
    )
    resources.apply_torch(plan)

    from .data import batching
    from .training import loop

    model_cfg = replace(cfg.model, vocab_size=tokenizer.vocab_size)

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
