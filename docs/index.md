# TritKit

**Pretrain small ternary language models from scratch, directly in Python.**

TritKit prepares a corpus, fits a tokenizer, trains a decoder-only Transformer
with ternary quantization-aware training (QAT), and exports a TQ1_0 GGUF for
llama.cpp. It supports CPU and CUDA and handles memory-aware batching,
checkpoint recovery, and validation-driven training decisions.

!!! info "Development documentation"
    These pages track the `main` branch. The released package is currently
    `0.0.5`; new auto sizing and shorthand on main are unreleased. See
    [installation](getting-started.md) for both options.

## Start here

| I want to… | Read |
| --- | --- |
| Train my first model | [Get started](getting-started.md) |
| Prepare local or Hugging Face data | [Data and tokenization](data.md) |
| Pick a model size and configure training | [Training and model planning](training.md) |
| Improve quality and compare experiments | [Adaptive quality](quality.md) |
| Resume training or inspect loss | [Checkpoints and metrics](checkpoints.md) |
| Generate text in Python or llama.cpp | [Inference and GGUF](inference.md) |
| Look up a Python signature | [Python API](reference/pretraining.md) |

## Minimal Python workflow

```python
from tritkit import pretrain, generate

run = pretrain("./data", tokens=1_000_000)
print(run.gguf_path)
print(generate(run.checkpoint, "Once upon a time"))
```

The source must contain enough unique text for training and evaluation. A short
run verifies the pipeline, not language understanding. TritKit trains base
text-continuation models, not instruction-tuned chat assistants.

[Development Colab notebook](https://colab.research.google.com/github/onlygummy/tritkit/blob/main/colab/pretraining-dev.ipynb) ·
[GitHub repository](https://github.com/onlygummy/tritkit) ·
[Issue tracker](https://github.com/onlygummy/tritkit/issues)
