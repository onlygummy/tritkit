"""Train a small ternary language model on the corpus in `data/`.

Run from the repository root after `uv sync`:

    uv run python example/legacy/download_data.py
    uv run python example/legacy/train.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import tritkit

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "runs"
MAX_STEPS = 500


def build_config() -> tritkit.Config:
    """Small CPU configuration; MAX_STEPS keeps the example quick to run."""
    return tritkit.Config(
        model=tritkit.ModelConfig(),
        train=tritkit.TrainConfig(max_steps=MAX_STEPS),
        output=OUTPUT_DIR,
    )


def train() -> tritkit.RunResult:
    # Detection picks the most specific well-supported mode. For the Alpaca
    # corpus this is `instruction`, so no mode setting is needed here.
    return tritkit.run(DATA_DIR, config=build_config())


def main() -> int:
    try:
        result = train()
    except KeyboardInterrupt:
        print(
            "\nstopped; rerun the same command to continue",
            file=sys.stderr,
        )
        return 130
    except tritkit.TritkitError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"checkpoint: {result.checkpoint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
