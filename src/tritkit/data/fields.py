"""Optional mapping from source columns to the canonical record fields.

Detection and extraction read canonical keys (`text`, `question`, `answer`,
`instruction`, `input`, `output`, `messages`, `thinking`, `reasoning`).
Standard corpora need no mapping. When a corpus stores those values under
other column names, a `FieldMapping` renames only the listed columns before
detection and extraction; unmapped columns keep their canonical names.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import fields as dataclass_fields

from ..errors import ConfigError


@dataclass(frozen=True)
class FieldMapping:
    """Source column names to read as canonical record fields.

    Each attribute names the source column holding that canonical field, for
    example `FieldMapping(question="problem", answer="solution")`. Unset
    attributes keep the canonical column name. Mapping a field that is not in
    a record leaves that record's canonical field untouched.
    """

    text: str | None = None
    question: str | None = None
    answer: str | None = None
    instruction: str | None = None
    input: str | None = None
    output: str | None = None
    messages: str | None = None
    thinking: str | None = None
    reasoning: str | None = None

    def __post_init__(self) -> None:
        for item in dataclass_fields(self):
            value = getattr(self, item.name)
            if value is None:
                continue
            if not isinstance(value, str) or not value.strip():
                raise ConfigError(
                    f"field mapping for {item.name!r} must be a non-empty "
                    f"column name, got {value!r}"
                )
            object.__setattr__(self, item.name, value.strip())

    def __bool__(self) -> bool:
        return any(
            getattr(self, item.name) is not None
            for item in dataclass_fields(self)
        )

    def pairs(self) -> tuple[tuple[str, str], ...]:
        """Return `(canonical, source)` pairs for every mapped column."""
        return tuple(
            (item.name, getattr(self, item.name))
            for item in dataclass_fields(self)
            if getattr(self, item.name) is not None
        )

    def apply(self, records: list[dict]) -> list[dict]:
        """Return records copied with mapped source columns renamed.

        A mapped source column takes precedence for its canonical field when
        present; otherwise the record is left as it was. The input records are
        never modified.
        """
        if not self:
            return records
        mapped: list[dict] = []
        for record in records:
            if not isinstance(record, dict):
                mapped.append(record)
                continue
            copy = dict(record)
            for canonical, source in self.pairs():
                if source in record:
                    copy[canonical] = record[source]
            mapped.append(copy)
        return mapped
