# TritKit

TritKit pretrains small ternary language models from scratch through a Python
API. Train from a local corpus or a Hugging Face dataset, then open the exported
TQ1_0 GGUF in llama.cpp.

[Python documentation](https://onlygummy.github.io/tritkit/) (development) · [API source](src/tritkit)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/onlygummy/tritkit/blob/v0.0.5/colab/pretraining.ipynb) (release)

## Features

- **Python-first pretraining.** Start from a Hugging Face dataset, a local
  TXT, JSONL or Parquet file, or a directory of files with `pretrain()`.
  TritKit counts the prepared train tokens, automatically schedules optimizer updates and
  reports both corpus tokens and processed training tokens.
- **Automatic hardware and memory management.** TritKit checks CUDA and free
  VRAM and estimates the training memory footprint before choosing a device
  and microbatch. CUDA can use BF16, FP16 with gradient scaling, or FP32; CPU
  uses FP32. The estimate is a starting point, not a guarantee of available
  memory. It limits CPU threads and can shrink the microbatch under memory
  pressure while keeping the effective batch size through gradient accumulation.
- **Ternary models for llama.cpp.** Train a built-in model preset or your own
  configuration with ternary QAT. Export standard GPT-NeoX TQ1_0 GGUF for
  inference in llama.cpp.
- **Reusable data and training state.** Cache tokenized corpora and resume
  interrupted runs with matching settings and saved optimizer and RNG state.
- **Reliable evaluation and run metrics.** Compare models on fixed held-out
  windows, distinguish completed updates from the best exported checkpoint,
  and inspect per-run JSONL metrics.
- **Quality-aware automatic training.** Audit corpus and tokenizer statistics,
  filter conservative corruption signals, adjust evaluation cadence, reduce
  learning rate on a validation plateau, and stop early when justified.

## Quickstart

Install TritKit with Python 3.12 or newer.

```sh
pip install tritkit==0.0.5
```

The latest release tag is pinned above. This README describes development on
`main`; to try the unreleased features, install from a checkout or use:

```sh
pip install git+https://github.com/onlygummy/tritkit.git@main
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

The Colab badge opens the latest released notebook, not the development branch.
The notebook includes **Run Ask** and a separate **Download GGUF** cell.
For a short local smoke test, run `uv run python example/pretrain.py` from a
checkout. It uses the small synthetic Thai corpus in `example/smoke-corpus.txt`.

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
a named split, a pinned revision, the optional Thai filter, or an advanced
corpus preparation target.

```python
from tritkit import DatasetConfig, pretrain

run = pretrain(
    DatasetConfig("org/my-dataset", split="train", text_field="body"),
)
```

## Control training

By default TritKit uses the prepared train corpus token count as the training
budget. On development `main`, count arguments also accept shorthand such as
`"500K"`, `"1.5M"`, `"20M"`, and `"1B"` (decimal multipliers). Integer
arguments continue to work. The released v0.0.5 API uses integer token counts.

```python
run = pretrain("aisingapore/WangchanLION-Curated", tokens="20M")
```

The budget rounds up to a whole optimizer update. With eligible adaptive
training it is an upper bound, not a promise to execute every update. Each update processes
`effective_batch * block_size` tokens. By default TritKit draws shuffled
non-overlapping, complete context windows before repeating an epoch (an
incomplete trailing window is skipped). A shorter budget can stop partway
through an epoch. Choose `TrainConfig(sampling="random")` for random
windows with replacement. Fixed validation/test windows make
loss comparisons independent of the current microbatch. The final summary
reports corpus tokens, completed optimizer updates and tokens processed
during training. In Python, read `run.train_tokens` and `run.processed_tokens`.

**Automatic corpus preparation (development):** without an explicit
`DatasetConfig.corpus_tokens`, TritKit targets the larger of 1,000,000
and the requested training token budget. With `tokens="20M"`, it aims to
prepare 20 million train tokens rather than repeatedly training on a small
default corpus. When `tokens` is omitted, the default target remains one
million and the processed budget is derived from the prepared train size.
Sources may be exhausted before reaching the target. More data can require
more preparation time, network bandwidth and disk space.

For repeated passes over a smaller corpus or for controlled comparisons,
set a separate explicit target:

```python
from tritkit import DatasetConfig, pretrain

run = pretrain(
    DatasetConfig("org/my-dataset", corpus_tokens="5M"),
    tokens="20M",
)
```

The corpus normalizes and deduplicates documents, assigns independent train,
validation and test splits, and fits the tokenizer only on training text.
For runs with enough scheduled updates and evaluation capacity, preparation
also aims for the configured minimum adaptive-validation windows (at least
32 when capacity permits) in **each** held-out split. It may scan beyond the
train target, with a bounded soft token limit; small or imbalanced sources
may still fall short. Reported counts, rather than nominal targets, determine
whether Adaptive Quality is eligible. Test loss is never used for tuning.

Pin the Hugging Face revision and use the same corpus target, held-out
preparation settings and tokenizer to compare runs. Prepared token shards
are cached under `.cache/tritkit/` by default. The report records the
requested target, auto/explicit mode, the cached target and any held-out
shortfall. Resume unfinished v0.0.5 runs with their original revision if the
new preparation policy changes their corpus identity.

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

## Quality-aware training

The default policy is deliberately bounded and reproducible. It does not
choose a new model architecture, increase your token budget, or tune on the
test split.

- Corpus preparation counts scanned, skipped, duplicate and accepted
  documents and reports fitted vocabulary and token density per split.
  The default conservative filter excludes embedded control characters and
  exceptionally long repetitions of one alphanumeric character that dominate
  a document. It does not enforce whitespace-based language rules (important
  for Thai), remove near-duplicates semantically, or claim to judge factual
  quality. Use `DatasetConfig(..., quality_filter="audit")` to flag these
  signals without additional filtering. Existing exact deduplication and
  normalization still apply. The cache manifest is versioned; newer runs
  rebuild old-format corpus caches rather than mixing filter policies.
  Resume an interrupted pre-quality run with its original code revision, or
  start a new output directory; its run identity is not silently rewritten.
- Adaptation is enabled only with at least 100 scheduled updates and 32
  complete, fixed validation windows under the default policy. Short smoke
  tests and tiny held-out sets keep the regular fixed schedule. When eligible,
  TritKit adjusts evaluation intervals and limits evaluation volume.
- If validation fails to improve by at least 0.005 loss units for three
  eligible evaluations, the next learning rate is multiplied by 0.5. After
  two reductions and another plateau, training stops early. The best
  checkpoint is still selected by strict minimum validation loss, regardless
  of the patience threshold. Learning-rate policy and patience resume with
  the optimizer state.
- The held-out test split is evaluated only after selection. The new
  `quality_report.json` includes data counts, tokenizer statistics, baseline
  and selected validation loss/perplexity, test loss, token/parameter ratios,
  planned vs completed updates, policy decisions and diagnostic advice.
  Loss alone is not proof of quality, and comparisons across tokenizers or
  different evaluation inputs are not reliable.

The simple API uses the defaults:

```python
run = pretrain("./data")
print(run.stop_reason, run.step, run.planned_steps)
print(run.quality_report_path)
```

For experiments that need a fixed update budget, disable early stopping, or
disable the policy entirely to preserve a fixed evaluation/LR schedule:

```python
from tritkit import QualityConfig, TrainConfig, pretrain

run = pretrain(
    "./data",
    train=TrainConfig(quality=QualityConfig(early_stopping=False)),
)
# For a controlled fixed-schedule baseline:
# TrainConfig(quality=QualityConfig(enabled=False))
```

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
checkpoint with `tritkit.generate(run.checkpoint, "ประเทศไทยมี")`. Python
inference projects only the final token and uses a KV cache until the context
window slides; it then rebuilds the cropped context to preserve the same
semantics. Pass `use_cache=False` to compare with uncached generation.

## Save and resume a run

Each call without an explicit `output` creates a fresh directory under
`runs/`. For a run you want to resume, pass a stable `output` path and reuse
the same data and training settings. On Colab, use a mounted
Google Drive path for `output` and `cache_dir` to persist files across
sessions. Use the same device type (CPU or CUDA) for exact RNG restoration.
Checkpoint and optimizer state are committed as a recoverable pair;
training resumes from the last completed update rather than an interrupted
partial update. Changing training settings or sampling semantics requires a
new run. The adaptive policy is part of the run identity.

The returned `run.step` counts completed optimizer updates, while
`run.best_step` and `run.best_val_loss` identify the checkpoint selected during
training. `run.val_loss` (also `run.exported_val_loss`) and `run.test_loss`
are measured after loading the serialized selected checkpoint; they may
differ slightly from the QAT selection metric. `run.final_val_loss` records
the validation loss at the final update.

## Training metrics and benchmarks

Each run writes `metrics.jsonl` beside its checkpoint. The JSON Lines journal
records completed optimizer updates, evaluations and checkpoint steps, with
loss, perplexity, actual processed tokens, tokens per second, learning rate,
the active device/precision/batch plan, process RAM and observed CUDA memory
counters. Unavailable measurements are `null`. On resume, records after
the recovered checkpoint are discarded before new observations are appended.

Run `uv run python benchmarks/bench_train.py --preset nano` for a short training
benchmark using the bundled text. See [BENCHMARK.md](BENCHMARK.md) for measured
results and options.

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

The GGUF integration test invokes a real `llama-completion` executable if
available on PATH or through the `TRITKIT_LLAMA_COMPLETION` environment variable.
It skips when no executable is installed locally. CI runs it with a
checksum-pinned official llama.cpp CPU release on Ubuntu/Python 3.12.
