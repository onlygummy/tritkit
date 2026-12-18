"""Command handlers: each maps parsed arguments to one public API call."""

from __future__ import annotations

import argparse

from ..config import Config, TrainConfig
from ..data.detect import detect
from ..generate import Generator, generate
from ..run import run
from .interactive import ask_loop


def detect_command(args: argparse.Namespace) -> int:
    detection = detect(args.path)
    print(detection.describe())
    return 0


def train_command(args: argparse.Namespace) -> int:
    config = None
    if args.resume is not None:
        config = Config(train=TrainConfig(resume=args.resume))
    result = run(
        args.data,
        config=config,
        output=args.output,
        max_steps=args.max_steps,
        seed=args.seed,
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
