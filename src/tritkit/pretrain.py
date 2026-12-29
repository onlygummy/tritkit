"""Token-budget pretraining without automatic mode selection."""

from dataclasses import replace
from pathlib import Path
from shutil import copyfile

from .config import Config, ModelConfig, TrainConfig
from .data.corpus import DatasetConfig, digest, prepare
from .data.streams import Prepared
from .data.tokenizer import BPETokenizer
from .errors import ConfigError, DataError
from .run import RunResult, _fit, _paths
from .training import resources


def pretrain(
    dataset: str | Path | DatasetConfig,
    *,
    tokens: int = 100_000,
    model: ModelConfig | None = None,
    train: TrainConfig | None = None,
    output: str | Path = "runs",
    cache_dir: str | Path = ".cache/tritkit",
    export: tuple[str, ...] = ("gguf",),
) -> RunResult:
    """Round the requested token budget up to a whole optimizer update."""
    model = model or ModelConfig()
    train = train or TrainConfig(seed=42)
    if not isinstance(tokens, int) or tokens < 1:
        raise ConfigError("tokens must be a positive integer")
    if not 259 <= model.vocab_size <= 65536:
        raise ConfigError("byte BPE requires vocab_size between 259 and 65536")
    update = train.effective_batch * model.block_size
    steps = (tokens + update - 1) // update
    train = replace(
        train, max_steps=steps, warmup_steps=min(train.warmup_steps, steps // 50)
    )
    cfg = Config(model=model, train=train, output=Path(output), export=export)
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
            tokens,
            model.block_size,
            train.seed,
        )
    except (OSError, ValueError) as exc:
        raise DataError(f"Cannot prepare {source.source}: {exc}") from exc
    cfg.output.mkdir(parents=True, exist_ok=True)
    paths = replace(
        _paths(cfg.output), train_bin=folder / "train.bin", val_bin=folder / "val.bin"
    )
    copyfile(folder / "tokenizer.json", paths.tokenizer)
    counts, records = info["tokens"], info["records"]
    prepared = Prepared(
        BPETokenizer.load(paths.tokenizer), counts["train"], counts["val"], None, None
    )
    print(f"pretraining: {steps} updates × {update} tokens | corpus {counts}")
    result = _fit(
        cfg,
        cpu,
        paths,
        prepared,
        "pretraining",
        digest(folder / "manifest.json"),
        records["train"],
        records["val"],
        sharded=True,
    )
    return replace(result, test_tokens=counts["test"], cache_dir=folder)
