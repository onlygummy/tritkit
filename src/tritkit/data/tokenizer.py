"""Byte-level BPE for raw pretraining documents."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

BOS, PAD, END = "\x01", "\x02", "\x03"
SPECIALS = BOS + PAD + END


class Tokenizer(Protocol):
    """What every tokenizer here provides, so callers can be typed honestly."""

    @property
    def vocab_size(self) -> int: ...

    def encode(self, text: str) -> list[int]: ...
    def decode(self, ids) -> str: ...
    def special(self, marker: str) -> int: ...
    def save(self, path: Path) -> None: ...
    def to_dict(self) -> dict: ...


class BPETokenizer:
    """Byte-level BPE: one token is usually several characters.

    Byte level means any text encodes, Thai or not, with no vocabulary to
    curate by hand. The three control markers are declared as special tokens so
    they become one token each.
    """

    def __init__(self, inner) -> None:
        self._inner = inner

    @classmethod
    def train(cls, text: str | Iterable[str], vocab_size: int = 4096) -> BPETokenizer:
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

        inner = Tokenizer(models.BPE())
        inner.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        inner.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=list(SPECIALS),
            show_progress=False,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        inner.train_from_iterator([text] if isinstance(text, str) else text, trainer)
        return cls(inner)

    @property
    def vocab_size(self) -> int:
        return self._inner.get_vocab_size()

    def special(self, marker: str) -> int:
        return self._inner.token_to_id(marker)

    def encode(self, text: str) -> list[int]:
        return self._inner.encode(text, add_special_tokens=False).ids

    def decode(self, ids) -> str:
        return self._inner.decode(list(ids), skip_special_tokens=False)

    def save(self, path: Path) -> None:
        self._inner.save(str(path))

    @classmethod
    def load(cls, path: Path) -> BPETokenizer:
        from tokenizers import Tokenizer

        return cls(Tokenizer.from_file(str(path)))

    def to_dict(self) -> dict:
        return {"kind": "bpe", "payload": json.loads(self._inner.to_str())}

    @classmethod
    def from_dict(cls, payload: dict) -> BPETokenizer:
        from tokenizers import Tokenizer

        return cls(Tokenizer.from_str(json.dumps(payload["payload"])))
