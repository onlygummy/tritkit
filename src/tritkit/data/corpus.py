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

import numpy as np

from ..errors import DataError
from .records import SUFFIXES, find_files
from .tokenizer import END, BPETokenizer

SHARD_TOKENS = 16_777_216
PARTS = ("val", "test", "train")


@dataclass(frozen=True)
class DatasetConfig:
    source: str | Path
    split: str = "train"
    text_field: str | None = None
    revision: str | None = None
    thai: bool = False
    # Optional preparation target, independent of the training token budget.
    # None uses the library's default.
    corpus_tokens: int | None = None

    def __post_init__(self) -> None:
        if self.corpus_tokens is not None and (
            type(self.corpus_tokens) is not int or self.corpus_tokens < 1
        ):
            raise DataError("corpus_tokens must be a positive integer")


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


def documents(rows, cfg):
    # An empty SQLite filename creates a private temporary database.
    with closing(sqlite3.connect("")) as seen:
        seen.execute("PRAGMA cache_size=-4096")
        seen.execute("CREATE TABLE docs (hash BLOB PRIMARY KEY) WITHOUT ROWID")
        yield from _unique(rows, cfg, seen)


def _unique(rows, cfg, seen):
    for row in rows:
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
            continue
        text = unicodedata.normalize("NFC", text).strip()
        if not text or "�" in text:
            continue
        if cfg.thai and (
            not 80 <= len(text) <= 100000
            or sum("ก" <= c <= "๛" for c in text) < len(text) * 0.1
        ):
            continue
        key = re.sub(r"\s+", " ", text.casefold())
        h = hashlib.sha256(key.encode()).digest()
        if not seen.execute("INSERT OR IGNORE INTO docs VALUES (?)", (h,)).rowcount:
            continue
        bucket = int.from_bytes(h[:4], "big") % 100
        yield PARTS[min(bucket, 2)], text


def prefix_size(target):
    return min(50_000_000, max(1_000_000, target))


def build(folder, docs, vocab, target, minimum):
    exhausted = False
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
    with ExitStack() as stack:
        files = {
            p: stack.enter_context((folder / f"{p}.bin").open("wb")) for p in PARTS
        }
        for part, text in chain(prefix, docs):
            ids = tok.encode(text) + [tok.special(END)]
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
                read_all = False
                break
        else:
            exhausted = True
    if min(counts.values()) < minimum:
        raise DataError(
            f"Need at least {minimum} tokens per split, got {counts}. Supply more distinct documents."
        )
    return {
        "exhausted": exhausted,
        "full_prefix": read_all,
        "tokens": counts,
        "records": records,
        "sha256": {f.name: digest(f) for f in folder.iterdir()},
    }


def prepare(cfg, root, vocab, target, block, seed):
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
        version=4,
        dataset=dataset,
        revision=revision,
        vocab=vocab,
        block=block,
        seed=seed,
    )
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
            if prior["full_prefix"] or (
                prefix_size(int(previous.name)) == prefix_size(target)
                and (prior["exhausted"] or prior["tokens"]["train"] >= target)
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
            with closing(documents(rows, cfg)) as docs:
                info = build(stage, docs, vocab, target, block + 2)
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
