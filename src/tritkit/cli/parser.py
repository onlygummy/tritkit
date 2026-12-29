"""Argument parser for the `tritkit` command line."""

from __future__ import annotations

import argparse
from pathlib import Path

from .. import __version__
from .commands import estimate_command, generate_command, pretrain_command


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tritkit",
        description=(
            "Pretrain ternary models from Hugging Face, JSONL or Parquet records."
        ),
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser(
        "pretrain", allow_abbrev=False, help="pretrain on raw text"
    )
    train.add_argument("--dataset", required=True, help="Hub dataset ID or local path")
    train.add_argument("--tokens", default=100_000, type=token_count)
    train.add_argument("--text-field")
    train.add_argument("--output", type=Path, default=Path("runs"))
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    train.add_argument("--thai", action="store_true")
    train.add_argument("--corpus-tokens", type=token_count)
    train.add_argument("--cache-dir", type=Path, default=Path(".cache/tritkit"))
    train.add_argument(
        "--export", choices=["gguf", "ternary", "onnx", "none"], default="ternary"
    )
    plan = subparsers.add_parser(
        "estimate", allow_abbrev=False, help="estimate model size"
    )
    plan.set_defaults(handler=estimate_command)
    for cmd in (train, plan):
        group = cmd.add_mutually_exclusive_group()
        group.add_argument("--model")
        group.add_argument("--parameters")
    train.set_defaults(handler=pretrain_command)

    generate_parser = subparsers.add_parser(
        "generate",
        help="generate text from a trained checkpoint",
    )
    generate_parser.add_argument("checkpoint", type=Path)
    generate_parser.add_argument(
        "prompt",
        nargs="?",
        default=None,
        help="single prompt; omit to ask questions at a prompt",
    )
    generate_parser.add_argument("--max-new-tokens", type=int, default=64)
    generate_parser.add_argument("--temperature", type=float, default=0.0)
    generate_parser.add_argument("--top-k", type=int, default=None)
    generate_parser.add_argument("--seed", type=int, default=None)
    generate_parser.add_argument("--device", default="cpu")
    generate_parser.set_defaults(handler=generate_command)

    return parser


def token_count(value):
    scale = {"K": 1000, "M": 1000000, "B": 1000000000}.get(value[-1:].upper(), 1)
    count = int(value[:-1] if scale > 1 else value) * scale
    if count <= 0:
        raise argparse.ArgumentTypeError("tokens must be positive")
    return count
