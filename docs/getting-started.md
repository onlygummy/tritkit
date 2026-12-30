# Get started

## Install

Python 3.12 or newer is required. Use a virtual environment.

=== "Development (matches these docs)"

    ```sh
    python -m pip install git+https://github.com/onlygummy/tritkit.git@main
    ```

=== "Released package"

    ```sh
    python -m pip install tritkit==0.0.5
    ```

    The documentation tracks main and may include changes after this release. For a
    release-matched example, use the
    [v0.0.5 README](https://github.com/onlygummy/tritkit/tree/v0.0.5).

TritKit automatically selects CPU or a suitable CUDA device; CPU uses FP32.
CUDA support depends on the installed PyTorch build, driver, and available
memory. [PyTorch installation guidance](https://pytorch.org/get-started/locally/)
can help select a CUDA-compatible build.

## Run the supplied smoke test

From a clone of the repository:

```sh
git clone https://github.com/onlygummy/tritkit.git
cd tritkit
uv sync --locked
uv run python example/pretrain.py
```

The included synthetic text is intentionally small. The output is a working
model artifact, not a useful general-purpose model.

## Train your own corpus

```python
from tritkit import DatasetConfig, pretrain

run = pretrain(
    DatasetConfig("./data", corpus_tokens=1_000_000),
    model="nano",
    tokens=1_000_000,
    output="./runs/first-model",
)

print(run.checkpoint)
print(run.gguf_path)
print(run.val_loss, run.test_loss)
print(run.quality_report_path)
```

Use a directory of TXT, JSONL, or Parquet files with sufficiently diverse
documents. [Data preparation](data.md) explains the splits and token budget.

## Try the notebook

No local installation is required for the
[development Colab notebook](https://colab.research.google.com/github/onlygummy/tritkit/blob/main/colab/pretraining-dev.ipynb).
The development notebook defaults to WangchanLION-Curated with a 20-million-token
corpus preparation target and a 20-million-token training budget. Select a GPU
runtime, then follow the notebook cells. The local smoke test above is much shorter.
Drive-mounted output and cache directories are useful for persisting runs. Colab GPU availability
varies; physical CUDA performance has not been established by the CPU smoke tests.

Next: [Training and model planning](training.md).
