# tritkit 0.0.2

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/onlygummy/tritkit/blob/main/colab/pretraining.ipynb)
Pretrain small ternary causal language models from scratch and generate text.
The CLI has three commands, `estimate`, `pretrain` and `generate`. Pretraining always uses
next-token prediction on raw documents, even when other columns are present.

## Quickstart

Use Python 3.12+ and uv from the repository root.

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

## Plan a model

```python
import tritkit

print(tritkit.estimate("tiny"))
plan = tritkit.estimate(parameters="10M")
print(plan.parameters, plan.ternary_parameters, plan.checkpoint_payload_bytes)
```

| Preset | Width | Layers | Heads | Context | Vocabulary | Parameters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| nano | 128 | 4 | 4 | 256 | 4,096 | 1,315,584 |
| micro | 256 | 4 | 4 | 512 | 8,192 | 5,252,608 |
| tiny | 256 | 8 | 8 | 512 | 16,384 | 10,504,704 |
| small | 384 | 10 | 6 | 1024 | 16,384 | 24,021,504 |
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

```sh
uv run tritkit estimate --parameters 10M
uv run tritkit pretrain --dataset ./data --parameters 10M --tokens 1M --output runs/local
uv run tritkit generate runs/local/checkpoint.safetensors "Once upon a time"
uv run tritkit pretrain --dataset aisingapore/WangchanLION-Curated --tokens 200M --output runs/hub
```

Pass a Hub ID, a TXT, JSONL or Parquet file, or a directory containing those files.
Use one document per line in TXT files. For structured files use one document per row with a `text` or `content` string, or specify
`--text-field body`. Enable Thai filtering with `--thai`. Use
a new output directory to start over. Omit the generation prompt to enter an interactive loop.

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
and warmup is capped at 2% of updates. Each evaluation is capped at roughly 10% of the training budget with at least one microbatch. Training samples random windows and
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

| Python export option | Output | Consumer |
| --- | --- | --- |
| `("ternary",)` | `checkpoint.ternary.gguf` | TritKit |
| `("gguf",)` | `checkpoint.gguf` | GPT-NeoX GGUF readers, Q8_0 or F32 |
| `("onnx",)` | `checkpoint.onnx` | ONNX with the export extra installed |
| `()` | Checkpoints only | TritKit |

The CLI accepts `--export ternary`, `gguf`, `onnx` or `none`.
TritKit stores rotated projection trits in GGML TQ1_0 blocks with separate
FP16 group scales and a Hadamard sign seed. This uses a custom `tritkit`
architecture. Stock llama.cpp cannot execute it. TritKit restores dense
weights for generation, so packed storage does not imply packed inference.

```sh
uv run tritkit generate runs/thai/checkpoint.ternary.gguf "ประเทศไทยมี"
```

## Compatibility

This release supports pretraining only. Use `pretrain` and `DatasetConfig`.
The old run, detection, field mapping, chat and instruction APIs were removed.
Start a new output directory. Version 1 checkpoints and resume files are
incompatible with format 2.

## Development

```sh
uv sync --locked --extra export
uv run --extra export pytest -q
uv run ruff check .
```

## CI and releases

Pull requests and pushes to main run pytest with the ONNX extra and build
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
