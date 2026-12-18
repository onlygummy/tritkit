"""Argument parser for the `tritkit` command line."""

from __future__ import annotations

import argparse
from pathlib import Path

from .. import __version__
from .commands import detect_command, generate_command, train_command


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tritkit",
        description=(
            "Train and run small ternary language models on CPU from JSONL "
            "or Parquet records."
        ),
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    detect_parser = subparsers.add_parser(
        "detect",
        help="report the training modes a corpus supports",
    )
    detect_parser.add_argument(
        "path", nargs="?", default=None,
        help="JSONL or Parquet file or directory (default: ./data)",
    )
    detect_parser.set_defaults(handler=detect_command)

    train_parser = subparsers.add_parser(
        "train",
        help="train or resume a model from your records",
    )
    train_parser.add_argument(
        "data", nargs="?", default=None,
        help="JSONL or Parquet file or directory (default: ./data)",
    )
    train_parser.add_argument(
        "--output", type=Path, default=None,
        help="output directory (default: runs)",
    )
    train_parser.add_argument(
        "--max-steps", type=int, default=None,
        help="training steps (default: 10000)",
    )
    train_parser.add_argument(
        "--seed", type=int, default=None,
        help="random seed",
    )
    train_parser.add_argument(
        "--resume", action=argparse.BooleanOptionalAction, default=None,
        help="continue a matching saved run (use --no-resume to start over)",
    )
    train_parser.set_defaults(handler=train_command)

    generate_parser = subparsers.add_parser(
        "generate",
        help="generate text from a trained checkpoint",
    )
    generate_parser.add_argument("checkpoint", type=Path)
    generate_parser.add_argument(
        "prompt", nargs="?", default=None,
        help="single prompt; omit to ask questions at a prompt",
    )
    generate_parser.add_argument("--max-new-tokens", type=int, default=64)
    generate_parser.add_argument("--temperature", type=float, default=0.0)
    generate_parser.add_argument("--top-k", type=int, default=None)
    generate_parser.add_argument("--seed", type=int, default=None)
    generate_parser.add_argument("--device", default="cpu")
    generate_parser.set_defaults(handler=generate_command)

    return parser
