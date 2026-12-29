"""Two tokenizers behind one interface: characters and byte-level BPE.

Char-level is the teaching option: one slot per distinct character keeps the
vocabulary small enough to print. BPE is the default: one token is usually
several characters, so the same model is faster per character and sees more
history per token.

Both expose encode, decode, encode_filtered, vocab_size, special, save,
to_dict and from_dict, so nothing downstream needs to know which one it has.

Three control characters mark chat structure. They are ordinary vocabulary
entries in both tokenizers, so a chat stream is built the same way.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

USER, ASSISTANT, END = "\x01", "\x02", "\x03"
SPECIALS = USER + ASSISTANT + END


class Tokenizer(Protocol):
    """What every tokenizer here provides, so callers can be typed honestly."""

    @property
    def vocab_size(self) -> int: ...

    def encode(self, text: str) -> list[int]: ...
    def decode(self, ids) -> str: ...
    def encode_filtered(self, text: str) -> tuple[list[int], set[str]]: ...
    def special(self, marker: str) -> int: ...
    def save(self, path: Path) -> None: ...
    def to_dict(self) -> dict: ...


@dataclass
class CharTokenizer:
    """One token per character; the vocabulary is the sorted character set."""

    itos: list[str]

    def __post_init__(self) -> None:
        self.stoi = {ch: i for i, ch in enumerate(self.itos)}

    @classmethod
    def train(cls, text: str, extra: str = "") -> CharTokenizer:
        """Every distinct character becomes one token, sorted for stability."""
        return cls(sorted(set(text) | set(extra)))

    @classmethod
    def load(cls, path: Path) -> CharTokenizer:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(list(payload["chars"]))

    def save(self, path: Path) -> None:
        Path(path).write_text(
            json.dumps({"kind": "char", "chars": self.itos}, ensure_ascii=False),
            encoding="utf-8",
        )

    def to_dict(self) -> dict:
        return {"kind": "char", "chars": self.itos}

    @classmethod
    def from_dict(cls, payload: dict) -> CharTokenizer:
        return cls(list(payload["chars"]))

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def special(self, marker: str) -> int:
        return self.stoi[marker]

    def encode(self, text: str) -> list[int]:
        return [self.stoi[ch] for ch in text]

    def decode(self, ids) -> str:
        return "".join(self.itos[i] for i in ids)

    def encode_filtered(self, text: str) -> tuple[list[int], set[str]]:
        """Encode what fits; return the characters that had to be dropped."""
        kept = [ch for ch in text if ch in self.stoi]
        return [self.stoi[ch] for ch in kept], set(text) - set(kept)


class BPETokenizer:
    """Byte-level BPE: one token is usually several characters.

    Byte level means any text encodes, Thai or not, with no vocabulary to
    curate by hand. The three chat markers are declared as special tokens so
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
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet() if not isinstance(text,str) else [],
        )
        inner.train_from_iterator([text] if isinstance(text,str) else text, trainer)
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

    def encode_filtered(self, text: str) -> tuple[list[int], set[str]]:
        return self.encode(text), set()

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


def from_dict_any(payload: dict):
    """Rebuild whichever tokenizer a checkpoint carries."""
    if payload.get("kind") == "bpe":
        return BPETokenizer.from_dict(payload)
    return CharTokenizer.from_dict(payload)
