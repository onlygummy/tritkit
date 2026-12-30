"""Stream documents once, fitting byte BPE on the training prefix only."""

import hashlib
import json
import re
import sqlite3
import tempfile
import unicodedata
from contextlib import ExitStack, closing
from dataclasses import asdict, dataclass
from itertools import chain
from pathlib import Path
from typing import Literal

import numpy as np

from ..budgets import parse_budget
from ..errors import DataError
from .records import SUFFIXES, find_files
from .tokenizer import END, BPETokenizer

SHARD_TOKENS = 16_777_216
PARTS = ("val", "test", "train")
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
REPETITION = re.compile(r"([^\W_])\1{63,}", re.UNICODE)
AUDIT_KEYS = (
    "scanned",
    "missing_text",
    "empty_or_replacement",
    "thai_filtered",
    "duplicates",
    "flagged_control",
    "flagged_repetition",
    "quality_rejected",
    "accepted",
)


def noise_reason(text: str) -> str | None:
    """Conservative, language-neutral corruption signals, not semantic grading."""
    if CONTROL.search(text):
        return "flagged_control"
    # Avoid rejecting normal punctuation, Thai without spaces, code indentation,
    # repeated words, tables or short sequences. Only exceptionally long runs
    # of one alphanumeric character dominating a document are flagged.
    if any(
        len(m.group()) >= max(64, len(text) // 2) for m in REPETITION.finditer(text)
    ):
        return "flagged_repetition"
    return None


@dataclass(frozen=True)
class DatasetConfig:
    """A local document source or streamed Hugging Face dataset.

    Attributes:
        source: Local TXT, JSONL, Parquet file, directory, or Hub dataset ID.
        split: Hub split to stream (local files ignore this).
        text_field: Custom text column; defaults to text or content.
        revision: Optional Hub revision pin for reproducibility.
        thai: Enable the optional Thai text heuristic.
        corpus_tokens: Optional prepared train-token target (integer or
            shorthand such as "20M"). None automatically targets at least
            one million tokens and the requested training budget.
        quality_filter: Conservative corruption rejection or audit-only mode.
            Normalization and exact deduplication always apply.
    """

    source: str | Path
    split: str = "train"
    text_field: str | None = None
    revision: str | None = None
    thai: bool = False
    # Explicit preparation target; None automatically sizes it to training.
    corpus_tokens: int | str | None = None
    quality_filter: Literal["conservative", "audit"] = "conservative"

    def __post_init__(self) -> None:
        if self.corpus_tokens is not None:
            object.__setattr__(
                self,
                "corpus_tokens",
                parse_budget(self.corpus_tokens, "corpus_tokens", DataError),
            )
        if self.quality_filter not in ("conservative", "audit"):
            raise DataError("quality_filter must be 'conservative' or 'audit'")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def local_rows(files):
    for path in files:
        if path.suffix.lower() == ".parquet":
            from pyarrow.parquet import ParquetFile

            with ParquetFile(path) as parquet:
                for batch in parquet.iter_batches(batch_size=512):
                    yield from batch.to_pylist()
        else:
            with path.open(encoding="utf-8") as f:
                for number, line in enumerate(f, 1):
                    if line.strip():
                        if path.suffix.lower() == ".txt":
                            yield {"text": line}
                            continue
                        try:
                            yield json.loads(line)
                        except ValueError as exc:
                            raise DataError(f"{path}:{number}: invalid JSON") from exc


def remote_rows(cfg, revision, seed, cache):
    from datasets import load_dataset

    rows = load_dataset(
        cfg.source, split=cfg.split, revision=revision, streaming=True, cache_dir=cache
    )
    yield from rows.shuffle(seed=seed, buffer_size=1000)


def documents(rows, cfg, audit: dict[str, int] | None = None):
    if audit is None:
        audit = dict.fromkeys(AUDIT_KEYS, 0)
    # An empty SQLite filename creates a private temporary database.
    with closing(sqlite3.connect("")) as seen:
        seen.execute("PRAGMA cache_size=-4096")
        seen.execute("CREATE TABLE docs (hash BLOB PRIMARY KEY) WITHOUT ROWID")
        yield from _unique(rows, cfg, seen, audit)


def _unique(rows, cfg, seen, audit):
    for row in rows:
        audit["scanned"] += 1
        if not isinstance(row, dict):
            raise DataError("Expected a document object")
        if cfg.text_field:
            text = row.get(cfg.text_field)
        else:
            text = row.get("text") or row.get("content")
            if not text and cfg.thai and "instruction" in row:
                text = "\n".join(
                    str(row.get(k) or "") for k in ("instruction", "input", "output")
                )
        if not isinstance(text, str):
            audit["missing_text"] += 1
            continue
        text = unicodedata.normalize("NFC", text).strip()
        if not text or "�" in text:
            audit["empty_or_replacement"] += 1
            continue
        if cfg.thai and (
            not 80 <= len(text) <= 100000
            or sum("ก" <= c <= "๛" for c in text) < len(text) * 0.1
        ):
            audit["thai_filtered"] += 1
            continue
        reason = noise_reason(text)
        if reason is not None:
            audit[reason] += 1
            if cfg.quality_filter == "conservative":
                audit["quality_rejected"] += 1
                continue
        key = re.sub(r"\s+", " ", text.casefold())
        h = hashlib.sha256(key.encode()).digest()
        if not seen.execute("INSERT OR IGNORE INTO docs VALUES (?)", (h,)).rowcount:
            audit["duplicates"] += 1
            continue
        audit["accepted"] += 1
        bucket = int.from_bytes(h[:4], "big") % 100
        yield PARTS[min(bucket, 2)], text


def prefix_size(target):
    return min(50_000_000, max(1_000_000, target))


def build(folder, docs, vocab, target, minimum, *, holdout_target=None):
    # Preserve the former hard minimum for a valid training/evaluation window.
    # Larger held-out sets are a best-effort quality goal, not a reason to read
    # an unbounded number of useful tokens from an imbalanced stream.
    desired = max(minimum, holdout_target or minimum)
    soft_limit = target + max(target, 2 * desired)
    exhausted = False
    stop_reason = "source_exhausted"
    prefix = []
    size = 0
    for part, text in docs:
        prefix.append((part, text))
        if part == "train":
            size += len(text.encode())
        if size >= prefix_size(target):
            break
    read_all = size < prefix_size(target)
    if not size:
        raise DataError("No training text found. Check text_field and corpus size.")
    tok = BPETokenizer.train((s for p, s in prefix if p == "train"), vocab)
    tok.save(folder / "tokenizer.json")
    counts = dict.fromkeys(PARTS, 0)
    records = dict.fromkeys(PARTS, 0)
    characters = dict.fromkeys(PARTS, 0)
    utf8_bytes = dict.fromkeys(PARTS, 0)
    text_tokens = dict.fromkeys(PARTS, 0)
    with ExitStack() as stack:
        files = {
            p: stack.enter_context((folder / f"{p}.bin").open("wb")) for p in PARTS
        }
        for part, text in chain(prefix, docs):
            ids = tok.encode(text) + [tok.special(END)]
            characters[part] += len(text)
            utf8_bytes[part] += len(text.encode("utf-8"))
            text_tokens[part] += len(ids) - 1
            values = np.asarray(ids, dtype=np.uint16)
            while len(values):
                index, offset = divmod(counts[part], SHARD_TOKENS)
                if index and not offset:
                    files[part].close()
                    path = folder / f"{part}.{index:05d}.bin"
                    files[part] = stack.enter_context(path.open("wb"))
                n = min(len(values), SHARD_TOKENS - offset)
                files[part].write(values[:n].tobytes())
                counts[part] += n
                values = values[n:]
            records[part] += 1
            if counts["train"] >= target and min(counts.values()) >= minimum:
                if min(counts["val"], counts["test"]) >= desired:
                    read_all = False
                    stop_reason = "targets_met"
                    break
                if sum(counts.values()) >= soft_limit:
                    read_all = False
                    stop_reason = "holdout_scan_limit"
                    break
        else:
            exhausted = True
    if min(counts.values()) < minimum:
        raise DataError(
            f"Need at least {minimum} tokens per split, got {counts}. Supply more distinct documents."
        )
    info = {
        "exhausted": exhausted,
        "full_prefix": read_all,
        "tokens": counts,
        "records": records,
        "tokenizer_quality": {
            "requested_vocab": vocab,
            "fitted_vocab": tok.vocab_size,
            "splits": {
                p: {
                    "characters": characters[p],
                    "utf8_bytes": utf8_bytes[p],
                    "text_tokens": text_tokens[p],
                    "tokens_per_character": text_tokens[p] / max(1, characters[p]),
                    "bytes_per_token": utf8_bytes[p] / max(1, text_tokens[p]),
                }
                for p in PARTS
            },
        },
        "sha256": {f.name: digest(f) for f in folder.iterdir()},
    }
    if holdout_target is not None:
        info["holdout_preparation"] = {
            "target_tokens_per_split": desired,
            "soft_limit_total_tokens": soft_limit,
            "target_met": min(counts["val"], counts["test"]) >= desired,
            "stop_reason": stop_reason,
        }
    return info


def prepare(cfg, root, vocab, target, block, seed, *, holdout_target=None):
    if type(target) is not int or target < 1:
        raise DataError("Corpus preparation target must be a positive integer")
    source = Path(cfg.source)
    local = (
        isinstance(cfg.source, Path)
        or source.exists()
        or str(cfg.source).startswith((".", "/"))
        or source.suffix.lower() in SUFFIXES
    )
    if local:
        files = find_files(source)
        revision = [digest(f) for f in files]
        rows = local_rows(files)
    else:
        from huggingface_hub import HfApi

        revision = cfg.revision
        if not re.fullmatch("[0-9a-f]{40}", revision or ""):
            revision = HfApi().dataset_info(str(cfg.source), revision=revision).sha
        rows = remote_rows(cfg, revision, seed, str(root / "huggingface"))
    dataset = asdict(cfg)
    # The target lives in the folder name and manifest, not the dataset identity.
    # This preserves reuse of existing caches for the same source.
    dataset.pop("corpus_tokens")
    spec = dict(
        version=5,
        dataset=dataset,
        revision=revision,
        vocab=vocab,
        block=block,
        seed=seed,
    )
    # Isolate changed preparation semantics, while keeping the old cache
    # identity for small runs that use only the original hard minimum.
    if holdout_target is not None:
        spec["holdout_policy"] = {
            "version": 1,
            "target_tokens_per_split": holdout_target,
        }
    key = hashlib.sha256(
        json.dumps(spec, sort_keys=True, default=str).encode()
    ).hexdigest()
    base = root / key
    folder = base / str(target)
    if not folder.exists() and base.is_dir():
        for previous in sorted(base.iterdir()):
            if not previous.name.isdecimal() or int(previous.name) >= target:
                continue
            prior = json.loads((previous / "manifest.json").read_text())
            complete_holdout = prior.get("holdout_preparation", {}).get(
                "target_met", True
            )
            if prior["full_prefix"] or (
                prefix_size(int(previous.name)) == prefix_size(target)
                and (
                    prior["exhausted"]
                    or (complete_holdout and prior["tokens"]["train"] >= target)
                )
            ):
                folder = previous
                break
    manifest = folder / "manifest.json"
    if manifest.exists():
        info = json.loads(manifest.read_text())
        names = ["tokenizer.json"]
        for part in PARTS:
            names.extend(
                p.name for p in shard_paths(folder, part, info["tokens"][part])
            )
        for name in names:
            path = folder / name
            if not path.is_file() or digest(path) != info["sha256"][name]:
                raise DataError(f"Corrupt cache. Remove {folder} and retry.")
    else:
        base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as tmp:
            stage = Path(tmp)
            audit = dict.fromkeys(AUDIT_KEYS, 0)
            with closing(documents(rows, cfg, audit)) as docs:
                info = build(
                    stage,
                    docs,
                    vocab,
                    target,
                    block + 2,
                    holdout_target=holdout_target,
                )
            info["data_quality"] = {"filter": cfg.quality_filter, **audit}
            info["spec"] = spec
            info["corpus_target"] = target
            (stage / "manifest.json").write_text(
                json.dumps(info, default=str, indent=2)
            )
            stage.rename(folder)
    return folder, info


def shard_paths(folder, part, count):
    yield folder / f"{part}.bin"
    for index in range(1, (count - 1) // SHARD_TOKENS + 1):
        yield folder / f"{part}.{index:05d}.bin"
