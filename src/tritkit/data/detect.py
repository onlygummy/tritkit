"""Detect which training modes a corpus can support.

A record is inspected by its field shape, not by a filename convention. One
record may fit more than one mode: a chat log that carries tool calls fits
both `messages` and `tool_calling`, and a question/answer record that carries
a reasoning field fits both `instruction` and `reasoning`. `run()` uses the
detected counts and the specificity preference below to choose one mode
automatically, without asking for a mode setting.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .fields import FieldMapping
from .records import load_records

MODES = ("pretraining", "instruction", "messages", "reasoning", "tool_calling")
# When several modes cover a comparable share of the records, prefer the more
# specific (richer supervision) mode over generic messages or raw text.
MODE_PRIORITY = (
    "tool_calling", "reasoning", "instruction", "messages", "pretraining",
)
_ROLES = {"system", "user", "assistant", "tool", "function"}
_THINK_TAGS = ("<think", "</think")


def text_of(value) -> str | None:
    """Return a non-blank string, or None for anything else."""
    if isinstance(value, str) and value.strip():
        return value
    return None


def message_content(message: dict) -> str:
    """Text of a message: a string, None, or a list of content parts."""
    value = message.get("content")
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = [
            part.get("text", "")
            for part in value
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
        return "\n".join(parts)
    return ""


def message_reasoning(message: dict) -> str:
    """Separate reasoning text when the record stores it outside content."""
    for key in ("reasoning_content", "reasoning"):
        value = message.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def has_think_tags(text: str) -> bool:
    lowered = text.lower()
    return any(tag in lowered for tag in _THINK_TAGS)


def has_tool_calls(message: dict) -> bool:
    value = message.get("tool_calls")
    if isinstance(value, list):
        return len(value) > 0
    if isinstance(value, dict):
        return len(value) > 0
    if isinstance(value, str):
        return bool(value.strip())
    return False


def pair_fields(record: dict) -> tuple[str, str] | None:
    """(question, answer) from a QA shape or an instruction/output shape."""
    question = text_of(record.get("question"))
    answer = text_of(record.get("answer"))
    if question and answer:
        return question, answer
    instruction = text_of(record.get("instruction"))
    output = text_of(record.get("output"))
    if instruction and output:
        extra = text_of(record.get("input"))
        prompt = f"{instruction}\n{extra}" if extra else instruction
        return prompt, output
    return None


def thinking_field(record: dict) -> str | None:
    """The record-level thinking/reasoning field, if it has one."""
    for key in ("thinking", "reasoning"):
        value = text_of(record.get(key))
        if value:
            return value
    return None


def messages_field(record: dict) -> list[dict] | None:
    """The message list when the record has a valid ChatGPT-style shape."""
    value = record.get("messages")
    if not isinstance(value, list) or not value:
        return None
    for message in value:
        if not isinstance(message, dict):
            return None
        role = message.get("role")
        if not isinstance(role, str) or role.strip().lower() not in _ROLES:
            return None
    return value


def _assistant_messages(messages: list[dict]) -> list[dict]:
    return [
        message for message in messages
        if message["role"].strip().lower() == "assistant"
    ]


def _messages_have_tools(messages: list[dict]) -> bool:
    for message in messages:
        if message["role"].strip().lower() in ("tool", "function"):
            return True
        if message["role"].strip().lower() == "assistant" \
                and has_tool_calls(message):
            return True
    return False


def _messages_have_reasoning(messages: list[dict]) -> bool:
    for message in _assistant_messages(messages):
        if message_reasoning(message):
            return True
        if has_think_tags(message_content(message)):
            return True
    return False


def record_modes(record) -> tuple[str, ...]:
    """Every mode this single record can train, in canonical order."""
    if not isinstance(record, dict):
        return ()
    modes: set[str] = set()

    if text_of(record.get("text")):
        modes.add("pretraining")

    if pair_fields(record) is not None:
        modes.add("instruction")
        if thinking_field(record) is not None:
            modes.add("reasoning")

    messages = messages_field(record)
    if messages is not None and _assistant_messages(messages):
        modes.add("messages")
        if _messages_have_tools(messages):
            modes.add("tool_calling")
        if _messages_have_reasoning(messages):
            modes.add("reasoning")

    return tuple(mode for mode in MODES if mode in modes)


@dataclass(frozen=True)
class Detection:
    """Summary of what a corpus holds, without any record data."""

    total: int
    counts: dict[str, int]
    unknown: int

    @property
    def modes(self) -> tuple[str, ...]:
        """Candidate modes in canonical order, zero counts excluded."""
        return tuple(mode for mode in MODES if self.counts.get(mode, 0))

    @property
    def primary_mode(self) -> str | None:
        """The mode to train when the caller does not pass one.

        A minor single stray record should not turn a mostly raw corpus into
        an instruction run: candidates with less than half the count of the
        most common candidate are ignored. Among comparable candidates, the
        more specific mode wins (for example `instruction` over `pretraining`
        for an Alpaca-style corpus carrying both fields).
        """
        candidates = self.modes
        if not candidates:
            return None
        highest = max(self.counts[mode] for mode in candidates)
        threshold = max(1, (highest + 1) // 2)
        eligible = {
            mode for mode in candidates if self.counts[mode] >= threshold
        }
        return next(mode for mode in MODE_PRIORITY if mode in eligible)

    def describe(self) -> str:
        """One-line summary for reports and error messages."""
        rows = [f"{mode} {self.counts[mode]}" for mode in self.modes]
        if self.unknown:
            rows.append(f"unknown {self.unknown}")
        return f"{self.total} records: " + (", ".join(rows) or "none")


def detect_records(records: list[dict]) -> Detection:
    """Count records per training mode and how many match no mode."""
    counts = {mode: 0 for mode in MODES}
    unknown = 0
    for record in records:
        modes = record_modes(record)
        if not modes:
            unknown += 1
        for mode in modes:
            counts[mode] += 1
    return Detection(total=len(records), counts=counts, unknown=unknown)


def detect(
    source: Path | str | None = None,
    *,
    fields: FieldMapping | None = None,
) -> Detection:
    """Read `source` (default `data/`) and report the modes it can train.

    `fields` optionally renames non-standard source columns to the canonical
    record fields before detection.
    """
    records = load_records(Path(source) if source is not None else Path("data"))
    if fields is not None:
        records = fields.apply(records)
    return detect_records(records)


ACCEPTED_SHAPES = (
    '{"text": "..."} for pretraining; '
    '{"question": "...", "answer": "..."} or '
    '{"instruction": "...", "input": "...", "output": "..."} for instruction; '
    '{"messages": [{"role": "user", "content": "..."}, ...]} for messages; '
    '"thinking"/"reasoning" fields or  thinking tags for reasoning; '
    '"tool_calls" lists or role "tool" for tool_calling'
)
