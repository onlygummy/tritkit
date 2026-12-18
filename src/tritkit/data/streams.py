"""Turn validated examples into uint16 token arrays and a loss mask.

For mapping-style modes (instruction, messages, reasoning, tool calling)
each chat segment is:

    USER question ASSISTANT answer END

where the three control characters are single tokens in the vocabulary. The
mask is 0 over the question and the two markers before the answer and 1 over
the answer and END, so the loss is computed only over what the model should
produce.

Pretraining is one plain stream per split and has no mask.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..errors import DataError
from .examples import Example
from .tokenizer import ASSISTANT, END, USER, BPETokenizer, Tokenizer

DOCUMENT_SEPARATOR = "\n"


@dataclass(frozen=True)
class Prepared:
    """Summary of the token files written to the output directory."""

    tokenizer: Tokenizer
    train_tokens: int
    val_tokens: int
    train_loss_tokens: int | None
    val_loss_tokens: int | None
    dropped_val_chars: int = 0


def build_tokenizer(text: str, vocab_size: int) -> BPETokenizer:
    """Build the byte-level BPE tokenizer from the training text only."""
    return BPETokenizer.train(text, vocab_size)


def _answer_text(example: Example, mode: str) -> str:
    """The assistant target for one pair, adding think tags for reasoning."""
    if mode == "reasoning" and example.thinking:
        return (
            f" Thinking\n{example.thinking}\n response\n{example.answer}"
        )
    return example.answer


def _message_parts(example: Example) -> list[str]:
    parts: list[str] = []
    for message in example.messages:
        parts.append(message.content)
        parts.append(message.reasoning)
        parts.append(message.tool_calls)
    return parts


def _training_text(examples: list[Example], mode: str) -> str:
    """Plain text the tokenizer learns from; never includes validation rows."""
    if mode == "pretraining":
        return DOCUMENT_SEPARATOR.join(example.text for example in examples)
    pieces: list[str] = []
    for example in examples:
        if example.kind == "pair":
            pieces.append(example.question)
            pieces.append(_answer_text(example, mode))
        else:
            pieces.extend(p for p in _message_parts(example) if p)
    return DOCUMENT_SEPARATOR.join(pieces)


def _emit_pair(tokenizer: Tokenizer, example: Example, mode: str,
               dropped: set[str]) -> tuple[list[int], list[int]]:
    question_ids, missed_q = tokenizer.encode_filtered(example.question)
    answer_ids, missed_a = tokenizer.encode_filtered(
        _answer_text(example, mode)
    )
    dropped |= missed_q | missed_a
    ids = (
        [tokenizer.special(USER)]
        + question_ids
        + [tokenizer.special(ASSISTANT)]
        + answer_ids
        + [tokenizer.special(END)]
    )
    mask = (
        [0] * (2 + len(question_ids))
        + [1] * (len(answer_ids) + 1)
    )
    return ids, mask


def _emit_chat(tokenizer: Tokenizer, example: Example,
               dropped: set[str]) -> tuple[list[int], list[int]]:
    ids: list[int] = []
    mask: list[int] = []
    for message in example.messages:
        if message.role == "assistant":
            text = ""
            if message.reasoning:
                text += (
                    f" Thinking\n{message.reasoning}\n response\n"
                )
            text += message.content
            if message.tool_calls:
                text += ("\n" if text else "") + message.tool_calls
            if not text:
                continue
            content_ids, missed = tokenizer.encode_filtered(text)
            dropped |= missed
            ids.extend(
                [tokenizer.special(ASSISTANT)] + content_ids
                + [tokenizer.special(END)]
            )
            mask.extend([0] + [1] * (len(content_ids) + 1))
        else:
            if not message.content:
                continue
            content_ids, missed = tokenizer.encode_filtered(message.content)
            dropped |= missed
            ids.extend([tokenizer.special(USER)] + content_ids)
            mask.extend([0] * (1 + len(content_ids)))
    return ids, mask


def _encode_split(tokenizer: Tokenizer, examples: list[Example], mode: str):
    dropped: set[str] = set()
    if mode == "pretraining":
        text = DOCUMENT_SEPARATOR.join(example.text for example in examples)
        ids, missed = tokenizer.encode_filtered(text)
        dropped |= missed
        return np.array(ids, dtype=np.uint16), None, dropped

    ids: list[int] = []
    mask: list[int] = []
    for example in examples:
        if example.kind == "pair":
            part_ids, part_mask = _emit_pair(tokenizer, example, mode, dropped)
        else:
            part_ids, part_mask = _emit_chat(tokenizer, example, dropped)
        ids.extend(part_ids)
        mask.extend(part_mask)
    return (
        np.array(ids, dtype=np.uint16),
        np.array(mask, dtype=np.uint8),
        dropped,
    )


def _verify_roundtrip(tokenizer: Tokenizer, sample: str) -> None:
    """Prove the tokenizer is lossless before any artifact is written."""
    probe = sample[:40]
    if not probe:
        return
    if tokenizer.decode(tokenizer.encode(probe)) != probe:
        raise DataError(
            "tokenizer is not lossless; refusing to write any artifact"
        )


def _write(path: Path, payload: bytes) -> None:
    path.write_bytes(payload)


def prepare_streams(
    examples: list[Example],
    mode: str,
    *,
    vocab_size: int,
    output_dir: Path,
) -> Prepared:
    """Learn the tokenizer, encode both splits and write the token files.

    Only the training split contributes to the tokenizer vocabulary. A
    character seen only in validation is dropped with a reported count; a
    character seen in training that the tokenizer cannot encode is an error.
    """
    train = [example for example in examples if example.split == "train"]
    val = [example for example in examples if example.split == "val"]
    if not train:
        raise DataError("no training records; add rows or an explicit split")
    if not val:
        raise DataError(
            "no validation records; add more rows or mark some with "
            'split="val"'
        )

    text = _training_text(train, mode)
    tokenizer = build_tokenizer(text, vocab_size)
    if tokenizer.vocab_size > 65535:
        raise DataError(
            f"vocabulary of {tokenizer.vocab_size} does not fit in uint16"
        )
    _verify_roundtrip(tokenizer, text)

    train_ids, train_mask, dropped = _encode_split(tokenizer, train, mode)
    val_ids, val_mask, val_dropped = _encode_split(tokenizer, val, mode)
    if dropped:
        raise DataError(
            "training data contains characters outside the vocabulary: "
            f"{''.join(sorted(dropped))!r}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    _write(output_dir / "train.bin", train_ids.tobytes())
    _write(output_dir / "val.bin", val_ids.tobytes())
    if train_mask is None:
        (output_dir / "train_mask.bin").unlink(missing_ok=True)
        (output_dir / "val_mask.bin").unlink(missing_ok=True)
    else:
        _write(output_dir / "train_mask.bin", train_mask.tobytes())
        _write(output_dir / "val_mask.bin", val_mask.tobytes())
    tokenizer.save(output_dir / "tokenizer.json")

    return Prepared(
        tokenizer=tokenizer,
        train_tokens=len(train_ids),
        val_tokens=len(val_ids),
        train_loss_tokens=None if train_mask is None else int(train_mask.sum()),
        val_loss_tokens=None if val_mask is None else int(val_mask.sum()),
        dropped_val_chars=len(val_dropped),
    )
