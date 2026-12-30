# Training benchmark

`benchmarks/bench_train.py` measures training time, process RAM and, when CUDA
is used, peak allocated/reserved VRAM for one TritKit run. Use the same
prepared data, seed, model, batch policy and host to make comparisons.

## Benchmark script

Run from the repository root:

```sh
# A fast pretraining smoke run with all QAT projections aligned
uv run python benchmarks/bench_train.py

# A larger, aligned preset and explicit data/budget
uv run python benchmarks/bench_train.py --preset micro --data ./data --tokens 819200 --batch-size 4
```

| Flag | Default | Sets |
| --- | --- | --- |
| `--data` | `example/smoke-corpus.txt` | Local input file or directory |
| `--tokens` | `32000` | Training token budget; integer or shorthand |
| `--corpus-tokens` | Auto | Optional prepared train corpus target; set explicitly for controlled budget comparisons |
| `--preset` | `nano` | Real aligned model preset |
| `--effective-batch` | `32` | Effective batch size |
| `--batch-size` | Effective batch | Requested microbatch |
| `--adaptive-quality` | Off | Allow validation-driven LR reductions and early stop |
| `--d-model` | Preset width | Model width (must be divisible by 256) |
| `--n-layers` | Preset layers | Number of layers |
| `--n-heads` | Preset heads | Number of attention heads |
| `--block-size` | Preset context | Context length in tokens |
| `--vocab-size` | Preset vocabulary | Tokenizer vocabulary target |
| `--output` | `benchmarks/runs` | Model artifacts per run |
| `--results` | `benchmarks/results` | JSON result per run |

The script lives outside `src/`, so the wheel does not include it. It disables
GGUF export and automatic resume to measure a fresh training run. Adaptive
quality policy is off by default for a fixed update budget; enable it with
`--adaptive-quality` for policy experiments. Width must
be divisible by the default ternary group size (256): the historical width of
128 left several projections unquantized and is not representative of a fully
ternary preset.

Each run writes model artifacts and `metrics.jsonl` to
`benchmarks/runs/<timestamp>/` and a JSON summary to
`benchmarks/results/bench-<timestamp>.json`. Both directories are gitignored.
The summary uses the actual `RunResult.processed_tokens` instead of assuming
the requested budget was consumed exactly. It reports wall time and training
loop time separately, throughput for both, hardware and software versions,
the observed device/precision/batch plan, and RSS sampled every 50 ms.
CUDA peak allocator counters are reported in bytes when observed; absent GPU
measurements are not represented as zero or estimated speed.

## CPU smoke baseline (2026-12-29)

Measured on the integrated development changes based on commit `6597065`
with the updated checkpoint, resource planner, epoch sampling and metrics.
This is one short smoke test, not a model-quality or GPU performance comparison.

Command: `python benchmarks/bench_train.py --preset nano` using Python 3.12.16,
PyTorch 2.16.0+cpu, Linux x86_64 on an AMD EPYC 9V74 virtual machine with 9
visible CPU cores, 9.73 GiB RAM and six TritKit training threads. No CUDA
device was available. The nano model, with all QAT projections aligned, used a fitted vocabulary
and the bundled synthetic Thai text file.

| Metric | Value |
| --- | --- |
| Actual parameters | 1,701,888 |
| Train / validation / test corpus tokens | 32,030 / 287 / 259 |
| Requested / processed training tokens | 32,000 / 32,768 |
| Optimizer updates | 4 |
| Effective / microbatch | 32 / 32 |
| Training loop time | 4.965 s |
| Wall time | 6.108 s |
| Training loop throughput | 6,600 tokens/s |
| End-to-end throughput | 5,365 tokens/s |
| Sampled peak process RSS | 1,033.4 MiB |
| Validation loss, initial → final | 6.2942 → 5.2075 |
| Selected checkpoint validation loss | 5.2073 |
| Held-out test loss | 5.2203 |
| CUDA / peak VRAM | Not measured (CPU run) |

The two held-out splits are intentionally tiny for a fast smoke test; the
loss values do not establish language quality. GPU benchmarks should run
the same preset, data and token budget on their own hardware (for example
Colab T4, or a BF16-capable GPU), and report measured results independently.
Do not extrapolate throughput from this one shared-CPU run.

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
