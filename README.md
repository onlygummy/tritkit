# TritKit

TritKit pretrains small ternary language models from scratch through a Python
API. Train from a local corpus or a Hugging Face dataset, then open the exported
TQ1_0 GGUF in llama.cpp.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/onlygummy/tritkit/blob/corpus-derived-training/colab/pretraining.ipynb)

## Features

- **Python-first pretraining.** Start from a Hugging Face dataset, a local
  TXT, JSONL or Parquet file, or a directory of files with `pretrain()`.
  TritKit counts the prepared train tokens, automatically schedules optimizer updates and
  reports both corpus tokens and processed training tokens.
- **Automatic hardware and memory management.** TritKit checks CUDA and free
  VRAM before choosing a device. On CUDA it uses BF16 when supported and
  FP32 otherwise. If the BF16 check fails, it reports the error and keeps
  CUDA in FP32. It limits CPU threads and can shrink the microbatch under
  memory pressure while keeping the effective batch size through gradient
  accumulation.
- **Ternary models for llama.cpp.** Train a built-in model preset or your own
  configuration with ternary QAT. Export standard GPT-NeoX TQ1_0 GGUF for
  inference in llama.cpp.
- **Reusable data and training state.** Cache tokenized corpora and resume
  interrupted runs with matching settings and saved optimizer and RNG state.

## Quickstart

Install TritKit with Python 3.12 or newer.

```sh
pip install tritkit==0.0.3
```

```python
from tritkit import pretrain

run = pretrain(
    "aisingapore/WangchanLION-Curated",
    tokens=1_000_000,
)
print(run.gguf_path)
```

This example streams Thai text and trains the default `nano` model with a
1,000,000-token budget. Review the
dataset terms before using it. The training log shows the chosen device,
precision and batch plan.

For a short test, open the Colab notebook or run `uv run python example/pretrain.py`
from a checkout. Both use the small synthetic Thai file in `example/smoke-corpus.txt`.
The notebook includes **Run Ask** and a separate **Download GGUF** cell.

To try the updates on this branch, install the preview using
`pip install git+https://github.com/onlygummy/tritkit.git@corpus-derived-training`.

## Bring your own data

Pass a Hugging Face dataset ID, a supported file, or a directory containing
supported files.

```python
run = pretrain("./documents.txt")
run = pretrain("./data")
```

A directory can mix TXT, JSONL and Parquet files. Files are read directly from
that directory. Put one document per line in TXT files. For JSONL and Parquet,
use a `text` or `content` column. Use `DatasetConfig` for a different column,
a named split, a pinned revision, or the optional Thai filter.

```python
from tritkit import DatasetConfig, pretrain

run = pretrain(
    DatasetConfig("org/my-dataset", split="train", text_field="body"),
)
```

## Control training

By default TritKit uses the prepared train corpus token count as the training
budget. To run a shorter or longer experiment on the same corpus, pass `tokens`.

```python
run = pretrain("aisingapore/WangchanLION-Curated", tokens=10_000_000)
```

The budget rounds up to a whole optimizer update. Each update processes
`effective_batch * block_size` tokens. The trainer samples random windows
and may revisit the same tokens. The final summary reports corpus tokens,
optimizer updates and tokens processed during training. In Python, read
`run.train_tokens` and `run.processed_tokens`.

Corpus preparation independently targets 1,000,000 train tokens by default.
It normalizes and deduplicates documents, assigns train, validation and test
splits, and fits the tokenizer on training text. Preparation may stop below
the target when the source runs out or read further to fill the held-out
splits. Changing `tokens` leaves the preparation target unchanged. Pin the
Hugging Face revision to prepare the same data across runs. Prepared token shards are
cached under `.cache/tritkit/` by default.

Use `estimate()` to compare models before training.

```python
from tritkit import estimate

print(estimate("nano").parameters)
print(estimate(parameters="10M").model)
```

Available presets are `nano`, `micro`, `tiny`, `small`, `medium`, `large`,
`xl` and `xxl`. Pass `model="tiny"`, a custom `ModelConfig`, or a parameter
budget such as `parameters="10M"` to `pretrain()`. Counts in `estimate()`
assume the target vocabulary. `run.params` reflects the fitted vocabulary.

## Open the exported GGUF

`run.gguf_path` points to `checkpoint.ternary.gguf`. The file uses GPT-NeoX
metadata and TQ1_0 attention and feed-forward projection weights. Standard
ternary export requires a model width divisible by 256 and a ternary group of
256, which the built-in presets use. Use `export=()` for checkpoint-only runs.

```sh
llama-completion -m /path/to/checkpoint.ternary.gguf -no-cnv -p "ประเทศไทยมี" -n 24
```

The example trains a base model for text continuation. A short training budget
is useful for testing the pipeline. Evaluate model quality on held-out data
after a longer run. You can also generate in Python from the safetensors
checkpoint with `tritkit.generate(run.checkpoint, "ประเทศไทยมี")`.

## Save and resume a run

Each call without an explicit `output` creates a fresh directory under
`runs/`. For a run you want to resume, pass a stable `output` path and reuse
the same data and training settings. On Colab, use a mounted
Google Drive path for `output` and `cache_dir` to persist files across
sessions. A new run is required when migrating checkpoints from 0.0.2 or changing training settings.

## Development

```sh
uv sync --locked
uv run python -m pytest -q
uv run ruff check
uv run ruff format --check
uv run ty check src
```

CI tests Ubuntu and Windows on Python 3.12 and 3.14. A matching version tag
builds the wheel and source distribution, publishes them to PyPI through
Trusted Publishing and attaches them to a GitHub Release.
