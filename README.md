# tritkit

Train small ternary-QAT causal language models on CPU from your own JSONL or Parquet records. Use the `tritkit` command for detection, training, and generation, or call the same Python API.

## Install

Install with `pip install tritkit`. The package is not yet published on PyPI and requires Python 3.14 or newer. It ships `py.typed` for type checkers. GGUF export is included; ONNX export requires the optional `export` extra: `pip install 'tritkit[export]'` (in this repository, `uv sync --extra export`).

Check the install:

```sh
tritkit --version
tritkit --help
```

`python -m tritkit` is equivalent. In this repository, run `uv sync` first, then use `uv run tritkit ...` for the same commands.

## Quickstart

1. Download the example corpus. Put `.jsonl` or `.parquet` files in `data/`:

   ```sh
   uv run python example/download_data.py
   ```

   The script fetches the Stanford Alpaca Parquet file into `data/`. The data is CC BY-NC 4.0 and intended for research/non-commercial use. `data/` is gitignored; do not commit it.

2. Detect the modes and record counts. The default path is `./data`:

   ```sh
   uv run tritkit detect data
   ```

3. Train a model:

   ```sh
   uv run tritkit train data --max-steps 500
   ```

   The command prints `checkpoint: <path>` after a completed run. Defaults are `./data`, output `runs`, 10000 steps, and GGUF export. Detection selects the training mode automatically; there is no mode flag. Among detected candidate modes, candidates with fewer than half the count of the most common candidate are ignored. Among the eligible candidates, priority is `tool_calling`, then `reasoning`, `instruction`, `messages`, and `pretraining`. For the Alpaca corpus, detection reports `pretraining` and `instruction` with comparable counts and selects `instruction`. `run()` raises `DetectionError` before writing only when no supported mode is detected. The CLI is a thin wrapper over `run()` and `generate()`. Full settings stay in Python dataclasses; there is no config or TOML file.

   The example default is 500 steps. Raise `MAX_STEPS` in `example/train.py` or pass a larger `--max-steps` before judging answer quality.

4. Generate answers. With no prompt argument, the command loads the checkpoint once and starts a loop: type a question at `ask> ` without shell quote characters, and it prints `A: <answer>`.

   ```sh
   uv run tritkit generate runs/checkpoint.safetensors
   ```

   A blank or whitespace-only line, end of input, or Ctrl+C leaves the loop. Each question is independent; earlier questions are not kept as context. Pass a quoted prompt for one-shot mode, which prints only the answer:

   ```sh
   uv run tritkit generate runs/checkpoint.safetensors "What are the three primary colors?"
   ```

   Defaults are `--max-new-tokens 64`, `--temperature 0.0` (greedy), no `--top-k`, no `--seed`, and `--device cpu`; these flags apply to every question in the loop. A temperature above 0 samples; `--seed` makes sampling reproducible. The prompt layout comes from the mode recorded in the checkpoint (`llm.mode`): `pretraining` treats the prompt as a raw continuation. Supervised modes wrap it as `USER prompt ASSISTANT` and stop at `END`. Older checkpoints without a recorded mode fall back to `instruction`.

For an installed package, drop `uv run` and run `tritkit` directly.

## Commands

| Command | Behavior |
| --- | --- |
| `tritkit --version`, `tritkit --help` | Print version or help. `python -m tritkit` runs the same CLI. |
| `tritkit detect [PATH]` | Report detected modes and record counts; default `./data`. |
| `tritkit train [PATH] [--output DIR] [--max-steps N] [--seed N] [--resume \| --no-resume]` | Train or resume. Defaults: `./data`, `runs`, 10000 steps; writes GGUF by default. `--resume` continues a matching run; `--no-resume` starts over. |
| `tritkit generate CHECKPOINT [PROMPT] [--max-new-tokens N] [--temperature T] [--top-k K] [--seed N] [--device DEVICE]` | Generate text. Omit `PROMPT` for the interactive question loop; pass it for one-shot output. Defaults: 64 tokens, temperature `0.0`, no `top-k`, no seed, device `cpu`. |

Detected modes and accepted record shapes:

| Mode | Record shape |
| --- | --- |
| `pretraining` | `{"text": "..."}` |
| `instruction` | `question`/`answer` or `instruction`/`input`/`output` |
| `messages` | `messages` list of role/content objects |
| `reasoning` | `thinking`/`reasoning` fields, reasoning in assistant messages, or `<think>` tags |
| `tool_calling` | `messages` with `tool_calls` or a `tool`/`function` role |

## Errors

`TritkitError` prints `error: ...` to stderr and exits 1. Ctrl+C prints `stopped` to stderr and exits 130.

## Python API

`tritkit.run(data=None, *, config=None, output=None, max_steps=None, seed=None, export=None, fields=None)` trains with defaults from `./data` and auto-selects the mode. `tritkit.detect(source=None, *, fields=None)` reports modes and counts. `tritkit.FieldMapping` is a frozen dataclass with optional source-column names for `text`, `question`, `answer`, `instruction`, `input`, `output`, `messages`, `thinking`, and `reasoning`. Use `Config(fields=...)` or pass it as `fields` to `run()` or `detect()` to read non-standard columns. Each attribute you set names the source column for that canonical field, for example `FieldMapping(question="problem", answer="solution")`; unset attributes keep the canonical names, a mapped source column takes precedence when present, and existing canonical columns remain otherwise. Standard corpora need no mapping, and automatic mode detection remains the default.

`tritkit.Generator(checkpoint, *, max_new_tokens=64, temperature=0.0, top_k=None, seed=None, device="cpu")` loads the checkpoint once and is callable with `prompt` to answer independent prompts; it keeps no prior prompts as context. `seed` resets for each call, so the same seeded prompt is reproducible. `tritkit.generate(checkpoint, prompt="", *, max_new_tokens=64, temperature=0.0, top_k=None, seed=None, device="cpu")` is the one-shot wrapper with the same signature and behavior; it returns generated text.

```python
import tritkit

result = tritkit.run()
print(result.mode)
print(result.checkpoint)
print(tritkit.detect("data").describe())
print(tritkit.generate(result.checkpoint, "What are the three primary colors?"))
gen = tritkit.Generator(result.checkpoint)
print(gen("What are the three primary colors?"))
```

Map `problem` and `solution` to `question` and `answer`, then export ONNX (requires the `export` extra):

```python
fields = tritkit.FieldMapping(question="problem", answer="solution")
print(tritkit.detect("data", fields=fields).describe())
result = tritkit.run("data", fields=fields, export=("onnx",))
print(result.exports["onnx"])
```

For advanced settings, build frozen dataclasses `Config`, `ModelConfig`, and `TrainConfig` in code and pass `config=...` to `run()`. `Config.fields` accepts a `FieldMapping`; `Config.export` defaults to `("gguf",)`. `run()` returns a `RunResult` with `mode` (the automatically selected mode), `output`, `checkpoint`, `exports`, `step`, `val_loss`, `params`, `train_records`, `val_records`, `train_tokens`, `val_tokens`, and `elapsed`. `exports` maps each written format to its path. New checkpoints record `llm.mode`.

`TrainConfig.progress=True` shows a one-line animated progress HUD on stderr when stderr is a terminal; set `progress=False` to disable it. The setting is display-only and excluded from the resume fingerprint. `example/train.py` writes to `runs` (`runs/checkpoint.safetensors` and `runs/checkpoint.gguf` by default) and sets no mode. `example/generate.py` starts the same `ask> ` loop by default using `runs/checkpoint.safetensors`; passing a quoted prompt stays one-shot and prints `Q:` and `A:`. It accepts `--checkpoint`, `--max-new-tokens`, `--temperature`, `--top-k`, `--seed`, and `--device` (no `--mode`). Both remain runnable examples for customizing or automating runs.

## Data and resume

Before training, the data report shows usable, train, val, skipped, and dropped counts. Drop reasons include empty, duplicate, and short records, for example `dropped 341 short answers (< 15 chars)`. Pretraining reports short text under 50 characters as `short (< 50 chars)`.

Ctrl+C and out-of-memory save a checkpoint and resume state. Rerunning with the same input and config continues automatically without a prompt and prints `resumed at step N/MAX from checkpoint.safetensors (resume=False starts over)`. If saved state does not match, a stderr message names the reason before starting fresh, such as `max_steps 500 -> 1000; the learning-rate schedule depends on max_steps`, tokenizer or model changes, or data or mode changes.

## Outputs and export

The output directory (`runs` by default) holds `tokenizer.json`, `train.bin`, `val.bin`, masks when applicable, `checkpoint.safetensors`, `best.safetensors`, and `resume.safetensors` while a run is incomplete. The safetensors checkpoint is the native artifact and carries config and tokenizer metadata. With the default export, the directory also holds `checkpoint.gguf`.

`Config.export` defaults to `("gguf",)` and `run()` writes `<checkpoint_stem>.gguf` in the output directory, so `runs/checkpoint.safetensors` produces `runs/checkpoint.gguf`. Combine formats with `run(export=("gguf", "onnx"))` or `Config(export=("gguf", "onnx"))`; `("onnx",)` writes `checkpoint.onnx`. Export files are written atomically, and `RunResult.exports` maps each format to its written path. The CLI uses the default export; configure export formats and `fields` through the Python API.

GGUF export targets llama.cpp with a `gptneox` graph, dequantized weights, and tokenizer metadata. It writes 2-D weights as Q8_0 when `d_model` is divisible by 32 and all weights as F32 otherwise. GGUF export requires the byte-level BPE tokenizer used by `run()`; checkpoints with a character tokenizer raise `ExportError`. ONNX export writes a logits-only graph with an `input_ids` input and a `logits` output, dynamic batch and sequence axes, and opset 17; it works with any tokenizer. The `gguf` package is a core dependency. ONNX export requires the optional `export` extra; missing export dependencies raise `ExportError` with install guidance.

## Development

For local development, run `uv sync`, then `uv run pytest -q` and `uv run ruff check .`.

## License

Apache-2.0. See [LICENSE](LICENSE).
