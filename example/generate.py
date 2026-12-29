"""Continue text from the checkpoint trained by `example/pretrain.py`.

Run from the repository root to ask questions in a loop:

    uv run python example/generate.py

Pass a prompt argument for one answer:

    uv run python example/generate.py "What are the three primary colors?"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import tritkit
from tritkit.cli.interactive import ask_loop

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "runs" / "thai" / "checkpoint.safetensors"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "prompt", nargs="?", default=None,
        help="single prompt; omit to ask questions at a prompt",
    )
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    options = {
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "seed": args.seed,
        "device": args.device,
    }
    try:
        if args.prompt is not None:
            answer = tritkit.generate(
                args.checkpoint, args.prompt, **options
            )
            print(f"Q: {args.prompt}")
            print(f"A: {answer}")
            return 0
        ask_loop(tritkit.Generator(args.checkpoint, **options))
        return 0
    except KeyboardInterrupt:
        print("stopped", file=sys.stderr)
        return 130
    except tritkit.TritkitError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
