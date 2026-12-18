"""Turn detected records into validated training examples for one mode.

A record that does not fit the chosen mode is skipped and counted. A record
that fits is normalised, given a content id and a deterministic split, then
dropped if it is empty, too short, or a duplicate of one already seen.

The normalised `Example` is what the stream builder renders into the
`USER` / `ASSISTANT` / `END` chat stream and its loss mask.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from .detect import (
    has_tool_calls,
    message_content,
    message_reasoning,
    messages_field,
    pair_fields,
    record_modes,
    thinking_field,
)
from .records import (
    MIN_ANSWER_CHARS,
    MIN_TEXT_CHARS,
    document_id,
    normalise,
    split_for,
)


@dataclass(frozen=True)
class Message:
    """One normalised chat turn.

    `reasoning` and `tool_calls` are kept separate from `content` so the
    renderer can decide how to show them in the assistant's reply.
    """

    role: str
    content: str = ""
    reasoning: str = ""
    tool_calls: str = ""


@dataclass(frozen=True)
class Example:
    """A validated record ready to render into tokens.

    `kind` is `text` for pretraining, `pair` for single-turn instruction or
    reasoning, and `chat` for a message list.
    """

    id: str
    split: str
    kind: str
    chars: int = 0
    text: str = ""
    question: str = ""
    answer: str = ""
    thinking: str = ""
    messages: tuple[Message, ...] = ()


def _tool_calls_text(value) -> str:
    if isinstance(value, str):
        return normalise(value)
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _normalise_messages(messages: list[dict]) -> tuple[Message, ...]:
    built: list[Message] = []
    for raw in messages:
        role = raw["role"].strip().lower()
        content = normalise(message_content(raw))
        reasoning = ""
        tool_calls = ""
        if role == "assistant":
            reasoning = normalise(message_reasoning(raw))
            if has_tool_calls(raw):
                tool_calls = _tool_calls_text(raw.get("tool_calls"))
        built.append(Message(role=role, content=content,
                             reasoning=reasoning, tool_calls=tool_calls))
    return tuple(built)


def _assistant_chars(messages: tuple[Message, ...]) -> int:
    return sum(
        len(message.content) + len(message.reasoning) + len(message.tool_calls)
        for message in messages
        if message.role == "assistant"
    )


def _build(raw: dict, mode: str) -> tuple[Example | None, str | None]:
    if mode == "pretraining":
        value = raw.get("text")
        if not isinstance(value, str):
            return None, "empty"
        text = normalise(value)
        if not text:
            return None, "empty"
        if len(text) < MIN_TEXT_CHARS:
            return None, "short"
        ident = document_id(mode, text)
        return Example(
            id=ident, split=split_for(raw, ident), kind="text",
            chars=len(text), text=text,
        ), None

    if mode in ("messages", "reasoning", "tool_calling"):
        messages = messages_field(raw)
        if messages is not None:
            normalised = _normalise_messages(messages)
            answer_chars = _assistant_chars(normalised)
            if answer_chars == 0:
                return None, "empty"
            if answer_chars < MIN_ANSWER_CHARS:
                return None, "short"
            canonical = json.dumps(
                [[m.role, m.content, m.reasoning, m.tool_calls]
                 for m in normalised],
                ensure_ascii=False,
            )
            ident = document_id(mode, canonical)
            chars = sum(
                len(m.content) + len(m.reasoning) + len(m.tool_calls)
                for m in normalised
            )
            return Example(
                id=ident, split=split_for(raw, ident), kind="chat",
                chars=chars, messages=normalised,
            ), None

    pair = pair_fields(raw)
    if pair is None:
        return None, "empty"
    question = normalise(pair[0])
    answer = normalise(pair[1])
    if not question or not answer:
        return None, "empty"
    if len(answer) < MIN_ANSWER_CHARS:
        return None, "short"

    thinking = ""
    if mode == "reasoning":
        raw_thinking = thinking_field(raw)
        thinking = normalise(raw_thinking) if raw_thinking else ""
    ident = document_id(mode, question, answer, thinking)
    return Example(
        id=ident, split=split_for(raw, ident), kind="pair",
        chars=len(question) + len(answer) + len(thinking),
        question=question, answer=answer, thinking=thinking,
    ), None


def _matches_mode(raw: dict, mode: str) -> bool:
    """Whether a record has the chosen mode's shape, even if its text is empty."""
    if mode == "pretraining":
        return "text" in raw
    return mode in record_modes(raw)


def extract_examples(
    records: list[dict], mode: str
) -> tuple[list[Example], dict[str, int], int]:
    """Validate records for `mode`.

    Returns `(examples, dropped, skipped)`. `dropped` counts records that
    matched the mode but were `empty`, `short` or `duplicate`. `skipped`
    counts records that did not match the mode at all. Examples are ordered
    by id so the stream is deterministic regardless of input order.
    """
    dropped = {"empty": 0, "short": 0, "duplicate": 0}
    seen: set[str] = set()
    examples: list[Example] = []
    skipped = 0

    for raw in records:
        if not isinstance(raw, dict) or not _matches_mode(raw, mode):
            skipped += 1
            continue
        example, reason = _build(raw, mode)
        if example is None:
            dropped[reason or "empty"] += 1
            continue
        if example.id in seen:
            dropped["duplicate"] += 1
            continue
        seen.add(example.id)
        examples.append(example)

    examples.sort(key=lambda example: example.id)
    return examples, dropped, skipped
