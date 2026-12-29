"""Command handlers: each maps parsed arguments to one public API call."""

from __future__ import annotations

import argparse

from ..config import TrainConfig
from ..data.corpus import DatasetConfig
from ..generate import Generator, generate
from ..pretrain import pretrain
from .interactive import ask_loop


def pretrain_command(args: argparse.Namespace) -> int:
    result = pretrain(
        DatasetConfig(args.dataset, text_field=args.text_field),
        tokens=args.tokens,
        output=args.output,
        train=TrainConfig(seed=args.seed, resume=args.resume),
    )
    print(f"checkpoint: {result.checkpoint}")
    return 0


def generate_command(args: argparse.Namespace) -> int:
    options = {
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "seed": args.seed,
        "device": args.device,
    }
    if args.prompt is not None:
        print(generate(args.checkpoint, args.prompt, **options))
        return 0
    ask_loop(Generator(args.checkpoint, **options))
    return 0
