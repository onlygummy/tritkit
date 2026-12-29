import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tritkit import DataError, DatasetConfig, ModelConfig, TrainConfig, pretrain
from tritkit.data.corpus import documents, prepare


def rows():
    return [
        {"text": f"เอกสาร {i} " + "ภาษาไทย " * 15, "instruction": "ignore"}
        for i in range(1200)
    ]


@pytest.mark.parametrize("kind", ["jsonl", "parquet"])
def test_pretrain_local(tmp_path, kind):
    path = tmp_path / f"data.{kind}"
    if kind == "jsonl":
        path.write_text("\n".join(map(json.dumps, rows())))
    else:
        pq.write_table(pa.Table.from_pylist(rows()), path)
    result = pretrain(
        path,
        tokens=17,
        output=tmp_path / "out",
        cache_dir=tmp_path / "cache",
        model=ModelConfig(
            d_model=16, n_heads=2, n_layers=1, block_size=8, vocab_size=300
        ),
        train=TrainConfig(
            effective_batch=2, batch_size=2, ternary_group=16, eval_batches=1
        ),
        export=(),
    )
    assert result.step == 2 and result.mode == "pretraining"
    assert result.checkpoint.exists()
    assert result.test_tokens > 0
    assert (result.cache_dir / "test.bin").stat().st_size == 2 * result.test_tokens


def test_stream_and_cache(tmp_path, monkeypatch):
    import datasets

    calls = []
    original = datasets.load_dataset
    path = tmp_path / "source.jsonl"
    path.write_text("\n".join(map(json.dumps, rows())))

    def load(name, **kwargs):
        calls.append((name, kwargs))
        return original(
            "json",
            data_files=str(path),
            streaming=kwargs["streaming"],
            split=kwargs["split"],
            cache_dir=kwargs["cache_dir"],
        )

    monkeypatch.setattr(datasets, "load_dataset", load)
    source = DatasetConfig("org/thai", revision="a" * 40, thai=True)
    args = (source, tmp_path, 300, 1000, 8, 42)
    folder, meta = prepare(*args)
    assert prepare(*args)[0] == folder
    assert calls == [
        (
            "org/thai",
            dict(
                split="train",
                revision="a" * 40,
                streaming=True,
                cache_dir=str(tmp_path / "huggingface"),
            ),
        )
    ]
    assert min(meta["records"].values()) > 0
    (folder / "test.bin").write_bytes(b"bad")
    with pytest.raises(DataError, match="Corrupt cache"):
        prepare(*args)


def test_normalized_documents():
    cfg = DatasetConfig("org/input", text_field="body")
    docs = list(
        documents([{"body": " café "}, {"body": "cafe\u0301"}, {"body": " "}], cfg)
    )
    assert len(docs) == 1 and docs[0][1] == "café"


def test_windows_cross_shards(tmp_path, monkeypatch):
    import numpy as np

    from tritkit.data import corpus
    from tritkit.data.batching import TokenShards

    monkeypatch.setattr(corpus, "SHARD_TOKENS", 5)
    docs = iter((part, "abcdefghij" * 5) for part in corpus.PARTS)
    info = corpus.build(tmp_path, docs, 259, 10, 5)
    paths = list(corpus.shard_paths(tmp_path, "train", info["tokens"]["train"]))
    assert len(paths) > 2
    stream = TokenShards(paths)
    expected = np.frombuffer(b"".join(p.read_bytes() for p in paths), dtype=np.uint16)
    np.testing.assert_array_equal(stream[3:17], expected[3:17])
    np.testing.assert_array_equal(stream[5:10], expected[5:10])
