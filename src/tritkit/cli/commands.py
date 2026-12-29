"""Command handlers: each maps parsed arguments to one public API call."""

from __future__ import annotations

import argparse
from dataclasses import replace

from ..data.corpus import DatasetConfig
from ..generate import Generator, generate
from ..pretrain import pretrain, training_plan
from .interactive import ask_loop


def pretrain_command(args: argparse.Namespace) -> int:
    model, train = training_plan(args.model, args.parameters, None)
    result = pretrain(
        DatasetConfig(
            args.dataset,
            text_field=args.text_field,
            thai=args.thai,
            corpus_tokens=args.corpus_tokens,
        ),
        tokens=args.tokens,
        model=model,
        cache_dir=args.cache_dir,
        export=() if args.export == "none" else (args.export,),
        output=args.output,
        train=replace(train, seed=args.seed, resume=args.resume),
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


def estimate_command(args):
    import json
    from dataclasses import asdict

    from ..presets import estimate

    print(
        json.dumps(asdict(estimate(args.model, parameters=args.parameters)), indent=2)
    )
    return 0
