"""Benchmark tritkit training time and process RAM on this machine.

Kept outside src/ so the benchmark never ships inside the wheel.
Each run writes its model output under benchmarks/runs/<timestamp>/ and
its result under benchmarks/results/bench-<timestamp>.json; both are
gitignored and stay local.

Usage:
    uv run python benchmarks/bench_train.py --max-steps 100
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import psutil

import tritkit
from tritkit import Config, ModelConfig, TrainConfig

SAMPLE_SECONDS = 0.05


class RssSampler:
    """Sample this process's RSS in a daemon thread for the whole run."""

    def __init__(self, interval: float = SAMPLE_SECONDS) -> None:
        self._interval = interval
        self._process = psutil.Process()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._samples: list[int] = []

    def _run(self) -> None:
        while not self._stop.is_set():
            self._samples.append(self._process.memory_info().rss)
            self._stop.wait(self._interval)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()

    @property
    def min_mb(self) -> float:
        return min(self._samples) / (1024 * 1024)

    @property
    def max_mb(self) -> float:
        return max(self._samples) / (1024 * 1024)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure tritkit training time and process RAM."
    )
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--effective-batch", type=int, default=32)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/runs"))
    parser.add_argument("--results", type=Path, default=Path("benchmarks/results"))
    return parser.parse_args()


def build_config(args: argparse.Namespace, stamp: str) -> Config:
    """Model and training settings for one benchmark run."""
    model = ModelConfig(
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        block_size=args.block_size,
        vocab_size=args.vocab_size,
    )
    # Keep TrainConfig.progress at its default (True) so the package's
    # progress line behaves exactly as in a normal run on a TTY.
    train = TrainConfig(
        effective_batch=args.effective_batch,
        batch_size=args.effective_batch,
        max_steps=args.max_steps,
        resume=False,
    )
    # No export: this benchmark measures training only.
    return Config(
        model=model,
        train=train,
        output=args.output / stamp,
        export=(),
    )


def result_payload(
    args: argparse.Namespace,
    config: Config,
    result: tritkit.RunResult | None,
    error: str | None,
    wall_seconds: float,
    sampler: RssSampler,
) -> dict:
    """Everything one benchmark run reports, including failures."""
    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "wall_seconds": round(wall_seconds, 3),
        "rss_min_mb": round(sampler.min_mb, 1),
        "rss_max_mb": round(sampler.max_mb, 1),
        "max_steps": args.max_steps,
        "model": asdict(config.model),
        "effective_batch": args.effective_batch,
        "error": error,
    }
    if result is not None:
        payload.update(
            {
                "elapsed_seconds": round(result.elapsed, 3),
                "step": result.step,
                "mode": result.mode,
                "params": result.params,
                "val_loss": result.val_loss,
                "train_records": result.train_records,
                "val_records": result.val_records,
                "train_tokens": result.train_tokens,
                "val_tokens": result.val_tokens,
                "checkpoint": str(result.checkpoint),
            }
        )
    return payload


def main() -> int:
    args = parse_args()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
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
            args.data,
            model=config.model,
            train=config.train,
            output=config.output,
            export=(),
            tokens=args.max_steps
            * config.train.effective_batch
            * config.model.block_size,
        )
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        wall_seconds = time.perf_counter() - started
        sampler.stop()
        payload = result_payload(args, config, result, error, wall_seconds, sampler)
        result_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"results: {result_path}")
        print(
            f"time: {wall_seconds:.1f}s | rss min {sampler.min_mb:.1f} MB"
            f" | rss max {sampler.max_mb:.1f} MB"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
