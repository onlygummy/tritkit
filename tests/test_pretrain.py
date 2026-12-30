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
    assert result.step == 2
    assert result.train_tokens > result.processed_tokens
    assert result.processed_tokens == result.step * 16
    assert result.checkpoint.exists()
    assert result.test_tokens > 0
    assert (result.cache_dir / "test.bin").stat().st_size == 2 * result.test_tokens


def test_processed_tokens_match_training_windows_after_ram_shrink(
    tmp_path, monkeypatch, capsys
):
    from tritkit.training import engine, resources

    path = tmp_path / "docs.txt"
    path.write_text("\n".join(row["text"] for row in rows()[:100]), encoding="utf-8")
    monkeypatch.setattr(resources, "probe_cpu", lambda: resources.CpuProbe(1, 1, 4, 2))
    monkeypatch.setattr(
        resources, "probe_gpu", lambda: resources.GpuProbe(available=False)
    )
    monkeypatch.setattr(resources, "available_ram_gb", lambda: 0.5)
    monkeypatch.setattr(resources, "process_rss_gb", lambda: 1.0)

    original = engine.draw_starts
    sampled = []

    def observe(data, block_size, count, rng):
        starts = original(data, block_size, count, rng)
        sampled.append(len(starts) * block_size)
        return starts

    monkeypatch.setattr(engine, "draw_starts", observe)
    result = pretrain(
        path,
        tokens=384,
        output=tmp_path / "out",
        cache_dir=tmp_path / "cache",
        model=ModelConfig(
            d_model=16, n_heads=2, n_layers=1, block_size=8, vocab_size=300
        ),
        train=TrainConfig(
            effective_batch=24,
            batch_size=3,
            ternary_group=16,
            eval_batches=1,
            eval_interval=1,
        ),
        export=(),
    )
    assert result.step == 2
    assert sampled == [192, 192]
    assert result.processed_tokens == sum(sampled) == 384
    assert "processed during training 384" in capsys.readouterr().out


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


def test_text_cache_and_native_export(tmp_path):

    from tritkit import estimate
    from tritkit.training.checkpoint import load

    path = tmp_path / "docs.txt"
    path.write_text("\n".join(row["text"] for row in rows()))
    source = DatasetConfig(path)
    cfg = ModelConfig(d_model=256, n_heads=2, n_layers=1, block_size=8, vocab_size=300)
    train = TrainConfig(
        effective_batch=2, batch_size=2, ternary_group=256, eval_batches=1
    )
    result = pretrain(
        source,
        tokens=16,
        model=cfg,
        train=train,
        output=tmp_path / "out",
        cache_dir=tmp_path / "cache",
        export=("ternary",),
    )
    assert result.test_loss > 0
    assert (
        prepare(source, tmp_path / "cache", 300, 1_000_000, 8, train.seed)[0]
        == result.cache_dir
    )
    longer = pretrain(
        source,
        tokens=31,
        model=cfg,
        train=train,
        output=tmp_path / "longer",
        cache_dir=tmp_path / "cache",
        export=(),
    )
    assert longer.cache_dir == result.cache_dir
    assert longer.train_tokens == result.train_tokens
    assert longer.processed_tokens == 32
    assert result.processed_tokens == 16

    a = load(result.checkpoint)
    import numpy as np
    from gguf import GGMLQuantizationType, GGUFReader, quants

    from tritkit.export import _permute_neox_rows

    reader = GGUFReader(result.exports["ternary"])
    assert reader.get_field("general.architecture").contents() == "gptneox"
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    assert (
        sum(t.tensor_type == GGMLQuantizationType.TQ1_0 for t in tensors.values()) == 4
    )
    q, k, v = a.model.blocks[0].attn.qkv.weight.detach().numpy().reshape(3, 256, 256)
    expected = np.concatenate(
        (_permute_neox_rows(q, cfg.n_heads), _permute_neox_rows(k, cfg.n_heads), v)
    )
    np.testing.assert_array_equal(
        quants.dequantize(
            tensors["blk.0.attn_qkv.weight"].data, GGMLQuantizationType.TQ1_0
        ),
        expected,
    )
    assert estimate(a.model_config, train=train).parameters == result.params


def test_exhausted_cache_reused(tmp_path):
    path = tmp_path / "local.txt"
    path.write_text("\n".join(row["text"] for row in rows()))
    source = DatasetConfig(path)
    first, info = prepare(source, tmp_path / "cache", 300, 500000, 8, 42)
    assert info["exhausted"]
    assert prepare(source, tmp_path / "cache", 300, 6000000, 8, 42)[0] == first


def test_default_export_and_bounded_eval(tmp_path, monkeypatch, capsys):
    from tritkit.training import engine

    calls = []
    original = engine.evaluate

    def observe(model, data, model_cfg, cfg, *args):
        calls.append(cfg.eval_batches)
        return original(model, data, model_cfg, cfg, *args)

    monkeypatch.setattr(engine, "evaluate", observe)
    from importlib import import_module

    monkeypatch.setattr(import_module("tritkit.pretrain"), "DEFAULT_CORPUS_TOKENS", 64)
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "documents"
    data.mkdir()
    corpus = rows()
    (data / "first.txt").write_text("\n".join(row["text"] for row in corpus[:5]))
    (data / "second.jsonl").write_text("\n".join(map(json.dumps, corpus[5:])))
    result = pretrain(
        "./documents",
        model=ModelConfig(
            d_model=256, n_heads=2, n_layers=1, block_size=8, vocab_size=300
        ),
        train=TrainConfig(batch_size=2, effective_batch=2, ternary_group=256),
    )
    assert calls == [max(1, result.step // 10)] * 4
    assert (
        f"processed during training {result.processed_tokens:,}"
        in capsys.readouterr().out
    )
    assert result.train_tokens <= result.processed_tokens < result.train_tokens + 16
    assert result.train_records + result.val_records > 5
    assert result.output.parent == tmp_path / "runs"
    assert result.gguf_path == result.output / "checkpoint.ternary.gguf"
    assert result.gguf_path.is_file()


@pytest.mark.parametrize("tokens", [0, -1, True, 1.5, "0", "1.5", "three"])
def test_invalid_training_token_budget(tokens):
    from tritkit import ConfigError

    with pytest.raises(ConfigError, match="tokens must be a positive integer"):
        pretrain("org/data", tokens=tokens)
