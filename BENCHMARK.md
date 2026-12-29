# Training benchmark on CPU

`benchmarks/bench_train.py` measures training time and process RAM for one tritkit run. The page records one completed run on the development machine.

## Benchmark script

Run it from the repository root:

```sh
uv run python benchmarks/bench_train.py
```

Options and defaults:

| Flag | Default | Sets |
| --- | --- | --- |
| `--data` | `data` | Input corpus directory |
| `--corpus-tokens` | `819200` | Train corpus token target |
| `--effective-batch` | `32` | Effective batch size |
| `--d-model` | `128` | Model width |
| `--n-layers` | `4` | Number of layers |
| `--n-heads` | `4` | Number of attention heads |
| `--block-size` | `256` | Context length in tokens |
| `--vocab-size` | `4096` | Tokenizer vocabulary size |
| `--output` | `benchmarks/runs` | Model artifacts per run |
| `--results` | `benchmarks/results` | JSON result per run |

The script lives outside `src/`, so the wheel does not include it. It measures training only: `export=()` disables GGUF and ONNX export, and `resume=False` disables resume. It records wall time around `tritkit.pretrain()` and keeps `RunResult.elapsed`, which times the training loop only. The difference between them is data preparation, startup and held-out evaluation. Process RSS (resident set size) is sampled with psutil every 50 ms in a background thread, and the minimum and maximum values go into the result.

Each run writes model artifacts to `benchmarks/runs/<timestamp>/` and a JSON result to `benchmarks/results/bench-<timestamp>.json`. Both directories are gitignored.

## Historical results

These measurements used an earlier instruction-training implementation. They are retained for reference and do not describe the current pretraining benchmark.

## Setup

### Machine

- CPU: AMD Ryzen 5 220 w/ Radeon 740M Graphics, 6 physical cores, 12 logical processors.
- GPU: none. `nvidia-smi` is absent, so tritkit runs CPU fp32 with 5 threads under its resource policy.
- RAM: 15.3 GB total. Free RAM during the run was 1.5 to 1.7 GB.

### Data

`data/` holds the Stanford Alpaca Parquet file (23.1 MB, CC BY-NC 4.0, gitignored). The historical input scan reported 52002 records: pretraining 52002, instruction 51974. The selected mode was `instruction`. The training run reports:

```text
records: usable 48573 | train 43768 | val 4805 | skipped 28 non-matching | dropped 3401 short answers (< 15 chars)
tokens: train 4,414,697 | val 490,337 | loss 3,401,390/379,729
```

### Run

The recorded run used `uv run python benchmarks/bench_train.py` with default settings. It started on 2026-12-18 at 16:42:22 and wrote `benchmarks/results/bench-20261218-164222.json` at 16:45:31. The result and the model artifacts stay local.

```text
model 1,315,584 parameters | 4 layers x 128 | block 256
compute cpu | 5 threads | fp32 | batch 32 (32 x 1) | 8,192 tokens/step
schedule 100 steps (~0.2 epochs) | eval every 250 | checkpoint every 500
memory 0.85 GB in this process | shrink below 1.28 GB free | 1.7 GB free
```

## Recorded results

Model settings: `d_model` 128, `n_heads` 4, `n_layers` 4, `block_size` 256, `dropout` 0.1, `vocab_size` 4096. Effective batch 32, mode `instruction`.

| Metric | Value |
| --- | --- |
| Wall time | 189.072 s (about 3:09) |
| Training elapsed (`RunResult.elapsed`) | 170.265 s |
| Steps | 100 of 100 |
| Time per step (derived) | 1.70 s |
| Throughput (derived) | about 4,810 tokens/s |
| Parameters | 1,315,584 |
| Val loss, step 0 to step 100 | 8.3434 to 7.0136 |
| Final train loss | 7.0309 |
| Peak RSS | 1703.4 MB |
| Minimum RSS | 26.5 MB |
| Train records / tokens | 43,768 / 4,414,697 |
| Val records / tokens | 4,805 / 490,337 |

## Observations

### Time

100 steps at 8,192 tokens per step took 170.265 s, about 1.70 s per step and about 4,810 tokens/s. Startup and data preparation account for the remaining 18.8 s of wall time (189.072 minus 170.265). The run consumed 819,200 tokens, about 0.19 epochs of the train split. At the same per-step rate, 500 steps take about 14 to 15 minutes, and 10,000 steps take about 4 h 44 min to 4 h 50 min, about 18.6 epochs of the train split. Those extrapolations exclude extra eval and checkpoint overhead.

### Memory

The 26.5 MB minimum is the baseline before torch is imported. After the first step the process reported 0.85 GB, and peak RSS was 1.70 GB. The RAM guard asks for `need_free_gb(peak) = max(0.25, 1.5 * peak)`. With 0.85 GB used at step one, the printed shrink threshold was 1.28 GB, below the 1.7 GB free. By the step-250 eval boundary, a peak of 1.70 GB raises that threshold to about 2.55 GB free. With 1.5 to 1.7 GB free, longer runs may hit the throttle that halves the micro batch (32 to 16, accum 1 to 2, effective batch unchanged).

### Loss

Validation loss fell from 8.3434 at step 0 to 7.0136 at step 100, and the final train loss was 7.0309. A 100-step run measures speed and RAM, not answer quality. The [README.md](README.md) quickstart uses 500 steps and tells you to raise the count before judging answer quality.

## Caveats

- The numbers come from one machine, one run, and one corpus. Free RAM varied between 1.5 and 1.7 GB during the run, so another run can differ.
- Peak RSS is the whole Python process, not only model tensors.
- Extrapolated times assume constant per-step speed and do not include eval, checkpoint, or throttle effects on longer runs.
- The result JSON and model artifacts are gitignored and exist only on the machine that ran the benchmark; this page is the shared record.
- The default 100 steps cover about 0.19 epochs, which is enough to measure speed and RAM for this model size and corpus, not training quality.
