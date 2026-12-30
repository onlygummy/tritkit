"""Benchmark tritkit training time and process RAM on this machine.

Kept outside src/ so the benchmark never ships inside the wheel.
Each run writes its model output under benchmarks/runs/<timestamp>/ and
its result under benchmarks/results/bench-<timestamp>.json; both are
gitignored and stay local.

Usage:
    uv run python benchmarks/bench_train.py --preset nano
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import threading
import time
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import psutil

import tritkit
from tritkit import Config, DatasetConfig, QualityConfig, TrainConfig
from tritkit.budgets import parse_budget

SAMPLE_SECONDS = 0.05


class RssSampler:
    """Sample this process's RSS in a daemon thread for the whole run."""

    def __init__(self, interval: float = SAMPLE_SECONDS) -> None:
        self._interval = interval
        self._process = psutil.Process()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._min: int | None = None
        self._max = 0

    def _run(self) -> None:
        while not self._stop.is_set():
            rss = self._process.memory_info().rss
            self._min = rss if self._min is None else min(self._min, rss)
            self._max = max(self._max, rss)
            self._stop.wait(self._interval)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()

    @property
    def min_mib(self) -> float:
        return (self._min or 0) / (1024 * 1024)

    @property
    def max_mib(self) -> float:
        return self._max / (1024 * 1024)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure tritkit training time, process RAM and GPU memory."
    )
    parser.add_argument("--data", type=Path, default=Path("example/smoke-corpus.txt"))
    parser.add_argument(
        "--tokens", type=lambda value: parse_budget(value, "tokens"), default=32_000
    )
    parser.add_argument(
        "--corpus-tokens",
        type=lambda value: parse_budget(value, "corpus_tokens"),
        help="Explicit prepared corpus target; omit for automatic sizing.",
    )
    parser.add_argument("--preset", choices=tuple(tritkit.PRESETS), default="nano")
    parser.add_argument("--effective-batch", type=int, default=32)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument(
        "--adaptive-quality",
        action="store_true",
        help="Allow validation-driven LR and early stopping; default is a fixed budget benchmark.",
    )
    parser.add_argument("--d-model", type=int)
    parser.add_argument("--n-layers", type=int)
    parser.add_argument("--n-heads", type=int)
    parser.add_argument("--block-size", type=int)
    parser.add_argument("--vocab-size", type=int)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/runs"))
    parser.add_argument("--results", type=Path, default=Path("benchmarks/results"))
    return parser.parse_args(argv)


def build_config(args: argparse.Namespace, stamp: str) -> Config:
    overrides = {
        key: value
        for key in ("d_model", "n_layers", "n_heads", "block_size", "vocab_size")
        if (value := getattr(args, key)) is not None
    }
    model = replace(tritkit.PRESETS[args.preset], **overrides)
    # Benchmark a genuinely ternary model, not the partially quantised
    # historical d_model=128 example (whose QKV and FFN-up skip 256 groups).
    if model.d_model % 256:
        raise tritkit.ConfigError("Benchmark width must be divisible by 256 for TQ1_0")
    train = TrainConfig(
        effective_batch=args.effective_batch,
        batch_size=(
            args.effective_batch if args.batch_size is None else args.batch_size
        ),
        resume=False,
        quality=QualityConfig(enabled=args.adaptive_quality),
    )
    # No export: report training only; the llama.cpp integration covers export.
    return Config(
        model=model,
        train=train,
        output=args.output / stamp,
        export=(),
    )


def hardware_payload() -> dict:
    cpu = platform.processor()
    if not cpu and sys.platform == "linux":
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    cpu = line.partition(":")[2].strip()
                    break
        except OSError:
            pass
    payload = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu": cpu or None,
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "ram_total_bytes": psutil.virtual_memory().total,
        "cuda": {"available": None},
    }
    # Avoid importing torch merely to gather metadata in a failed benchmark.
    torch = sys.modules.get("torch")
    if torch is None:
        return payload
    payload["torch"] = torch.__version__
    payload["cuda"]["available"] = False
    try:
        if torch.cuda.is_available():
            properties = torch.cuda.get_device_properties(0)
            payload["cuda"] = {
                "available": True,
                "name": properties.name,
                "total_vram_bytes": properties.total_memory,
                "compute_capability": [properties.major, properties.minor],
            }
    except (OSError, RuntimeError) as exc:
        payload["cuda"] = {"available": None, "probe_error": str(exc)}
    return payload


def metrics_summary(path: Path) -> dict:
    """Read the journal one record at a time (even for billion-token runs)."""
    if not path.is_file():
        return {}
    summary = {}
    with path.open(encoding="utf-8", errors="replace") as records:
        for line in records:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not isinstance(row, dict):
                continue
            if row.get("event") in ("start", "resume"):
                summary.setdefault("initial_microbatch", row.get("microbatch"))
            for key in ("device", "dtype", "threads", "microbatch", "grad_accum"):
                if row.get(key) is not None:
                    summary[key] = row[key]
            for key in ("vram_peak_allocated_bytes", "vram_peak_reserved_bytes"):
                if row.get(key) is not None:
                    summary[key] = max(summary.get(key, 0), row[key])
    return summary


def result_payload(
    args: argparse.Namespace,
    config: Config,
    result: tritkit.RunResult | None,
    error: str | None,
    wall_seconds: float,
    sampler: RssSampler,
) -> dict:
    """Everything one benchmark run reports, including failures."""
    metrics_path = config.output / "metrics.jsonl"
    payload = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "wall_seconds": round(wall_seconds, 3),
        "rss_min_mib": round(sampler.min_mib, 1),
        "rss_max_mib": round(sampler.max_mib, 1),
        "requested_training_tokens": args.tokens,
        "requested_corpus_tokens": args.corpus_tokens,
        "adaptive_quality": args.adaptive_quality,
        "preset": args.preset,
        "model": asdict(config.model),
        "effective_batch": args.effective_batch,
        "hardware": hardware_payload(),
        "compute": metrics_summary(metrics_path),
        "metrics": str(metrics_path) if metrics_path.is_file() else None,
        "error": error,
    }
    if result is not None:
        payload.update(
            {
                "elapsed_seconds": round(result.elapsed, 3),
                "step": result.step,
                "planned_steps": getattr(result, "planned_steps", None),
                "stop_reason": getattr(result, "stop_reason", None),
                "quality_report": str(config.output / "quality_report.json")
                if (config.output / "quality_report.json").is_file()
                else None,
                "best_step": getattr(result, "best_step", None),
                "mode": result.mode,
                "params": result.params,
                "val_loss": result.val_loss if math.isfinite(result.val_loss) else None,
                "test_loss": result.test_loss
                if math.isfinite(result.test_loss)
                else None,
                "train_records": result.train_records,
                "val_records": result.val_records,
                "train_tokens": result.train_tokens,
                "val_tokens": result.val_tokens,
                "test_tokens": result.test_tokens,
                "processed_tokens": result.processed_tokens,
                "tokens_per_training_second": (
                    result.processed_tokens / result.elapsed if result.elapsed else None
                ),
                "tokens_per_wall_second": (
                    result.processed_tokens / wall_seconds if wall_seconds else None
                ),
                "checkpoint": str(result.checkpoint),
            }
        )
    return payload


def main() -> int:
    args = parse_args()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    args.results.mkdir(parents=True, exist_ok=True)
    result_path = args.results / f"bench-{stamp}.json"
    config = build_config(args, stamp)

    sampler = RssSampler()
    sampler.start()
    started = time.perf_counter()
    result = None
    error = None
    try:
        result = tritkit.pretrain(
            DatasetConfig(args.data, corpus_tokens=args.corpus_tokens),
            tokens=args.tokens,
            model=config.model,
            train=config.train,
            output=config.output,
            export=(),
        )
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        wall_seconds = time.perf_counter() - started
        sampler.stop()
        payload = result_payload(args, config, result, error, wall_seconds, sampler)
        result_path.write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        print(f"results: {result_path}")
        print(
            f"time: {wall_seconds:.1f}s | rss min {sampler.min_mib:.1f} MiB"
            f" | rss max {sampler.max_mib:.1f} MiB"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
