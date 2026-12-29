"""Stream documents once, fitting byte BPE on the training prefix only."""

import hashlib
import json
import re
import tempfile
import unicodedata
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from itertools import chain
from pathlib import Path

import numpy as np

from ..errors import DataError
from .records import find_files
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
    seen = set()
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
        if h in seen:
            continue
        seen.add(h)
        bucket = int.from_bytes(h[:4], "big") % 100
        yield PARTS[min(bucket, 2)], text


def build(folder, docs, vocab, target, minimum):
    prefix = []
    size = 0
    for part, text in docs:
        prefix.append((part, text))
        if part == "train":
            size += len(text.encode())
        if size >= min(50_000_000, max(1_000_000, target)):
            break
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
                break
    if min(counts.values()) < minimum:
        raise DataError(
            f"Need at least {minimum} tokens per split, got {counts}. Supply more distinct documents."
        )
    return {
        "tokens": counts,
        "records": records,
        "sha256": {f.name: digest(f) for f in folder.iterdir()},
    }


def prepare(cfg, root, vocab, target, block, seed):
    source = Path(cfg.source)
    local = (
        isinstance(cfg.source, Path)
        or source.exists()
        or str(cfg.source).startswith((".", "/"))
        or source.suffix.lower() in (".jsonl", ".parquet")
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
    spec = dict(
        version=2,
        dataset=asdict(cfg),
        revision=revision,
        vocab=vocab,
        target=target,
        block=block,
        seed=seed,
    )
    key = hashlib.sha256(
        json.dumps(spec, sort_keys=True, default=str).encode()
    ).hexdigest()
    folder = root / key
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
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp)
            info = build(stage, documents(rows, cfg), vocab, target, block + 2)
            info["spec"] = spec
            (stage / "manifest.json").write_text(
                json.dumps(info, default=str, indent=2)
            )
            stage.rename(folder)
    return folder, info


def shard_paths(folder, part, count):
    yield folder / f"{part}.bin"
    for index in range(1, (count - 1) // SHARD_TOKENS + 1):
        yield folder / f"{part}.{index:05d}.bin"
