# tritkit 0.0.2

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/onlygummy/tritkit/blob/standard-ternary-gguf/colab/pretraining.ipynb)
Pretrain small ternary causal language models from scratch and generate text.
Pretraining uses next-token prediction on raw documents.

## Quickstart

Use Python 3.12 or newer. From a checkout, run `uv sync --locked` and
`uv run python example/pretrain.py`, or install the checkout with `pip install .`.

```python
from tritkit import pretrain

run = pretrain(
    "aisingapore/WangchanLION-Curated",
    tokens=1_000_000,
)
print(run.gguf_path)
```

This streams [WangchanLION-Curated](https://huggingface.co/datasets/aisingapore/WangchanLION-Curated)
from Hugging Face with a 1,000,000-token training budget and the nano model.
Review the dataset terms. Each call creates a fresh directory under `runs/`
unless you specify `output=`.

## Plan a model

```python
import tritkit

print(tritkit.estimate("tiny"))
plan = tritkit.estimate(parameters="10M")
print(plan.parameters, plan.ternary_parameters, plan.checkpoint_payload_bytes)
```

| Preset | Width | Layers | Heads | Context | Vocabulary | Parameters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| nano | 256 | 2 | 4 | 256 | 4,096 | 2,626,560 |
| micro | 256 | 4 | 4 | 512 | 8,192 | 5,252,608 |
| tiny | 256 | 8 | 8 | 512 | 16,384 | 10,504,704 |
| small | 512 | 5 | 8 | 1024 | 16,384 | 24,141,312 |
| medium | 512 | 16 | 8 | 1024 | 16,384 | 58,795,008 |
| large | 768 | 16 | 12 | 2048 | 32,768 | 138,524,160 |
| xl | 1024 | 24 | 16 | 2048 | 32,768 | 335,767,552 |
| xxl | 1536 | 32 | 24 | 2048 | 32,768 | 956,746,752 |

Pass `model="tiny"`, a custom `ModelConfig`, or `parameters="10M"` to
`pretrain`. The default is nano. A budget selects the largest candidate
that fits by trimming preset depth to at least four layers (one for nano).
The search caps at xxl. A 10M budget selects 7 layers at width 256 with
9,715,968 parameters. The fitted BPE vocabulary can be smaller.
`result.params` reports the actual count.

For width D, depth L and vocabulary V, the count is
`V*D + L*(12*D² + 9*D) + 2*D`. The output shares the token embedding.
RoPE has no trainable positions. Attention and FFN matrices with input
width divisible by the ternary group use ternary QAT. Biases, layer norms
and embeddings stay floating point.

The checkpoint payload excludes metadata. Training base memory assumes
FP32 parameters, gradients and two AdamW moments (16 bytes per parameter).
Activations, QAT caches and runtime buffers add to this figure. The suggested
20 tokens per parameter is a planning heuristic. It does not set the token budget.
Without an explicit TrainConfig, microbatch size shrinks for larger models
while the effective batch stays at 32. CUDA uses BF16 when supported and
FP32 otherwise. Large presets can exceed available memory.

## Use your own corpus

```python
from tritkit import pretrain

run = pretrain("./documents.txt")  # One file
run = pretrain("./data")  # All supported files directly in this directory
```

TritKit accepts TXT, JSONL and Parquet files. Use one document per line in TXT,
or one document per row in JSONL and Parquet. Structured files can use a
`text` or `content` column. Subdirectories are skipped.

### Dataset options

Use `DatasetConfig` to select a column, pin a Hub revision or enable Thai
filtering. Keep the same explicit output and training settings to resume
an interrupted run.

```python
from tritkit import DatasetConfig, pretrain

run = pretrain(
    DatasetConfig("org/my-dataset", split="train", text_field="body"),
    output="runs/my-experiment",
)
```

### Tokens and epochs

`tokens` sets how many tokens the optimizer processes, including repeats.
TritKit samples random windows from the prepared training corpus. The
approximate epoch count in the log divides processed tokens by corpus tokens.
An epoch with guaranteed coverage would require visiting every training
window once per pass.

With the default effective batch of 32 and context of 256, one update
processes 8,192 tokens. A budget of 1,000,000 rounds up to 123 updates.
For comparisons using a fixed corpus, set `DatasetConfig.corpus_tokens`
and pin the Hub revision before varying the training budget.

The token budget replaces `TrainConfig.max_steps`. Each update processes
`effective_batch * block_size` tokens. The budget rounds up to a full update
and warmup is capped at 2% of updates. Each evaluation is capped at roughly 10% of the training budget with at least one microbatch. Training samples random windows and
can reuse a smaller corpus. The default configuration uses the existing
2-layer GPT with direct ternary QAT. A matching interrupted run resumes
automatically. Pass a specific output directory if you intend to resume the same experiment.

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
  fitting and held-out splits. After training, `result.test_loss` averages sampled test windows using a separate seed. The test split never selects checkpoints.
- `.cache/tritkit/` holds checksummed uint16 shards, tokenizer and manifest.
  The cache key includes input hashes or Hub revision, preprocessing options,
  seed, vocabulary and context. Larger budgets reuse compatible cached
  corpora when enough tokens are present or the stream was exhausted.
  A changed BPE training sample or more required documents can trigger a rebuild.
  Set `DatasetConfig(source, corpus_tokens=1_000_000)` or `--corpus-tokens 1M`
  to keep the preparation target fixed across training budgets.
  Use `cache_dir=` to choose another writable directory. Deduplication
  uses a temporary SQLite index and requires writable temporary storage.
- The output includes `tokenizer.json`, `checkpoint.safetensors`,
  `best.safetensors` and `checkpoint.ternary.gguf` by default.

## Export and inference

Pretraining exports `checkpoint.ternary.gguf` with the GPT-NeoX architecture and
GGML TQ1_0 projection tensors. Embeddings use F16 and normalization and bias
tensors use F32. Export requires a model width divisible by 256 and a ternary
group of 256. Pass `export=()` for checkpoints only.

For raw continuation with llama.cpp:

```sh
llama-completion -m /path/to/checkpoint.ternary.gguf -no-cnv -p "ประเทศไทยมี" -n 24
```

For generation with TritKit, pass the safetensors checkpoint:

```python
from tritkit import generate

print(generate(run.checkpoint, "ประเทศไทยมี"))
```

Start a new output directory when migrating from release 0.0.2. The new
checkpoint format uses direct ternary weights in 256-column groups.

## Development

```sh
uv sync --locked
uv run pytest -q
uv run ruff check .
```

## CI and releases

Pull requests and pushes to main run pytest and build
the package on Ubuntu and Windows with Python 3.12 and 3.14. CI also runs
Ruff linting, formatting checks and ty on src. Dependabot checks uv and
GitHub Actions weekly.

Before the first release, configure a PyPI Trusted Publisher for project
`tritkit`, owner `onlygummy`, repository `tritkit`, workflow `publish.yml`
and GitHub environment `pypi`. Restrict that environment to release tags
and configure reviewers in GitHub as needed. No PyPI API token is required.

Update the package version in pyproject.toml and src/tritkit/__init__.py,
refresh uv.lock and merge after CI passes. Push a matching tag such as
`v0.0.1` or `v0.0.2rc1` from the reviewed commit. The workflow checks the
version, runs tests, builds the wheel and source distribution, publishes
both to PyPI via OIDC and attaches them to a GitHub Release. Alpha, beta
and release candidate tags create GitHub prereleases.

### Resuming in Colab

The notebook runs a short nano smoke test. Enable its Drive option to keep
token caches and run files across sessions. Rerun with the same run name,
dataset revision, device type and training budget to resume an interrupted
run. If an interruption occurs during an optimizer update, training resumes
from the latest saved checkpoint. If none exists, use a new run directory.

Version 0.0.2 records full-precision master weights alongside optimizer and
RNG state. Start a new run when migrating from 0.0.1. Use a new run directory
for a different token budget or after a completed run.
