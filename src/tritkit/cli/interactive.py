"""Shared question loop for the `tritkit generate` command and examples."""

from __future__ import annotations

from collections.abc import Callable

from ..generate import Generator


def ask_loop(
    generator: Generator,
    *,
    input_fn: Callable[[str], str] | None = None,
) -> None:
    """Ask independent questions until a blank line or end of input."""
    ask = input if input_fn is None else input_fn
    while True:
        try:
            question = ask("ask> ")
        except EOFError:
            return
        question = question.strip()
        if not question:
            return
        print(f"A: {generator(question)}")
