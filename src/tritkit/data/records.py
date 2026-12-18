"""Read JSONL and Parquet input and split records deterministically.

A corpus is one file or a directory of `.jsonl` and `.parquet` files. Each
record is one JSON object (one line of JSONL, or one row of Parquet). The
accepted field shapes are handled in `detect` and `examples`; this module
only reads records, normalises text and derives stable ids and splits.

Normalisation is NFC only: NFKC reorders Thai combining marks and corrupts
them. Zero-width characters are removed, line endings are unified and every
line is trimmed.

Every record's id is the first 16 hex characters of a hash of its content.
The split is a function of the id (90% train) unless the record explicitly
carries `split` as `train` or `val`, so rerunning never reshuffles the split.
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from pathlib import Path

from ..errors import DataError

SUFFIXES = (".jsonl", ".parquet")
TRAIN_RATIO = 0.9
ZERO_WIDTH = ("\u200b", "\u200c", "\u200d", "\ufeff")
MIN_TEXT_CHARS = 50  # prose: a whole document
MIN_ANSWER_CHARS = 15  # pairs and chats: the answer is what gets trained on


def normalise(text: str) -> str:
    """NFC, zero-width removed, line endings unified, every line trimmed."""
    text = unicodedata.normalize("NFC", text)
    for mark in ZERO_WIDTH:
        text = text.replace(mark, "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.strip() for line in text.split("\n")).strip()


def document_id(*parts: str) -> str:
    """Stable content id: 16 hex characters of sha256 over the parts."""
    return hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()[:16]


def in_train_split(ident: str) -> bool:
    """Deterministic by id, so re-running never reshuffles the split."""
    return int(ident[:8], 16) / 0xFFFFFFFF < TRAIN_RATIO


def split_for(row: dict, ident: str) -> str:
    """Explicit train/val wins, otherwise derived from the id."""
    requested = row.get("split")
    if isinstance(requested, str) and requested.strip().lower() in ("train", "val"):
        return requested.strip().lower()
    return "train" if in_train_split(ident) else "val"


def find_files(source: Path) -> list[Path]:
    """The input files under `source`: a file itself or a directory."""
    source = Path(source)
    if not source.exists():
        raise DataError(f"no input data at {source}; pass a .jsonl or .parquet file or a directory")
    if source.is_file():
        if source.suffix.lower() not in SUFFIXES:
            raise DataError(
                f"{source} is not a supported input; use .jsonl or .parquet"
            )
        return [source]

    files = sorted(
        path for path in source.iterdir()
        if path.is_file() and path.suffix.lower() in SUFFIXES
    )
    if not files:
        raise DataError(
            f"no .jsonl or .parquet files in {source}; "
            "put corpus files there or pass one file"
        )
    return files


def _read_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    try:
        with path.open(encoding="utf-8-sig") as handle:
            for lineno, line in enumerate(handle, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise DataError(
                        f"{path.name}:{lineno} is not valid JSON ({exc.msg})"
                    ) from exc
                if not isinstance(item, dict):
                    raise DataError(
                        f"{path.name}:{lineno} must hold a JSON object, "
                        f"got {type(item).__name__}"
                    )
                records.append(item)
    except OSError as exc:
        raise DataError(f"could not read {path}: {exc}") from exc
    return records


def _read_parquet(path: Path) -> list[dict]:
    try:
        import pyarrow.parquet as pq

        table = pq.read_table(path)
    except Exception as exc:
        raise DataError(f"could not read {path}: {exc}") from exc
    return [row for row in table.to_pylist() if isinstance(row, dict)]


def load_records(source: Path | str) -> list[dict]:
    """Read every record from a JSONL/Parquet file or a directory of them."""
    records: list[dict] = []
    for path in find_files(Path(source)):
        if path.suffix.lower() == ".jsonl":
            records.extend(_read_jsonl(path))
        else:
            records.extend(_read_parquet(path))
    if not records:
        raise DataError(f"no records found in {source}")
    return records
