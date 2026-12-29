# tritkit 0.0.1

Pretrain small ternary causal language models from scratch and generate text.
The CLI has two commands, `pretrain` and `generate`. Pretraining always uses
next-token prediction on raw documents, even when other columns are present.

## Quickstart

Use Python 3.14+ and uv from the repository root.

```sh
uv sync --locked
uv run python example/pretrain.py
uv run tritkit generate runs/thai/checkpoint.safetensors "ประเทศไทยมี"
```

The example streams [WangchanLION-Curated](https://huggingface.co/datasets/aisingapore/WangchanLION-Curated)
from Hugging Face. Check the dataset terms and make sure your machine has Hub
access. The example uses a 100,000-token smoke budget. Longer training is
needed for meaningful completions. It applies the notebook's Thai length and
character filters (80–100,000 characters, at least 10% Thai) and can flatten
instruction/input/output rows into plain text.

## Use your own corpus

```sh
uv run tritkit pretrain --dataset ./data --tokens 1M --output runs/local
uv run tritkit generate runs/local/checkpoint.safetensors "Once upon a time"
uv run tritkit pretrain --dataset aisingapore/WangchanLION-Curated --tokens 200M --output runs/hub
```

Pass a Hub ID, a JSONL or Parquet file, or a directory containing those files.
Use one document per row with a `text` or `content` string, or specify
`--text-field body`. The generic CLI does not apply the Thai filter. Use
`--no-resume` to start over. Omit the generation prompt to enter an interactive loop.

```python
from tritkit import DatasetConfig, ModelConfig, TrainConfig, pretrain, generate

result = pretrain(
    dataset=DatasetConfig("aisingapore/WangchanLION-Curated", thai=True),
    tokens=100_000,
    model=ModelConfig(block_size=256, vocab_size=4096),
    train=TrainConfig(seed=42, effective_batch=32, batch_size=8),
    output="runs/thai",
)
print(result.checkpoint, result.val_loss, result.cache_dir)
print(generate(result.checkpoint, "ประเทศไทยมี"))
```

The token budget replaces `TrainConfig.max_steps`. Each update processes
`effective_batch * block_size` tokens. The budget rounds up to a full update
and warmup is capped at 2% of updates. Training samples random windows and
can reuse a smaller corpus. The default configuration uses the existing
4-layer GPT with Hadamard ternary QAT. A matching interrupted run resumes
automatically. Use separate output directories for different experiments.

## Data and cache

- Hub streams resolve the requested revision to a commit and shuffle with
  a seeded buffer. Set `DatasetConfig(revision=...)` to a full commit SHA
  to reuse a completed cache without a Hub metadata lookup.
- Documents are normalized to NFC and deduplicated by case-folded text with
  whitespace collapsed. A stable document hash assigns approximately 98%
  to train, 1% to validation and 1% to test. Include enough distinct documents
  for at least `block_size + 2` tokens in **each** split.
- Byte-level BPE learns only from the training prefix (1–50 MB depending on
  budget). EOS separates documents. Preparation reads ahead for tokenizer
  fitting and held-out splits. Test tokens are reserved for later evaluation.
- `.cache/tritkit/` holds checksummed uint16 shards, tokenizer and manifest.
  The cache key includes input hashes or Hub revision, preprocessing options,
  seed, vocabulary, context and budget. Changing the learning rate reuses
  the cache. Use `cache_dir=` to choose another writable directory.
- The output includes `tokenizer.json`, `checkpoint.safetensors`,
  `best.safetensors` and a default GGUF export of the final checkpoint
  (GPT-NeoX Q8_0 or F32). Use `export=()` to skip export.

## Development

```sh
uv sync --locked --extra export
uv run --extra export pytest -q
uv run ruff check .
```

The previous Python entry points `run` and `detect` remain available for
compatibility. The legacy CLI commands `train` and `detect` were removed.
