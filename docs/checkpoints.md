# Checkpoints and metrics

## Resume a training run

```python
from tritkit import pretrain

# Rerun this same call after an interruption.
run = pretrain(
    "./data",
    tokens=4_000_000,
    output="./runs/experiment-01",
)
```

Use stable output and cache paths. Resume requires matching data, model and
training settings, including the adaptive policy, and the same device type
for exact RNG restoration. Completed optimizer updates are counted from
recoverable transactions. An interrupted partial update is not counted.
Resume a pre-adaptive-quality run, or a v0.0.5 run whose corpus identity
changes under automatic preparation, using its original revision; otherwise
use a new output directory. Set `TrainConfig(resume=False)`
to start at step zero; prefer a different output directory for new experiments.

If no output path is supplied, a fresh directory is created under `runs/`.

## Output artifacts

| Artifact | Meaning |
| --- | --- |
| `checkpoint.safetensors` | Selected model for Python inference |
| `tokenizer.json` | Fitted tokenizer |
| `checkpoint.ternary.gguf` | Export for llama.cpp (when enabled) |
| `metrics.jsonl` | Resume-aware training, evaluation and checkpoint journal |
| `quality_report.json` | Data, selection, adaptive decisions and quality diagnostics |
| Recovery checkpoint/state files | Internal state; keep the whole run folder for resume |

```python
import json

report = json.loads(run.quality_report_path.read_text(encoding="utf-8"))
print(report)
```

`metrics.jsonl` records elapsed update progress, losses, perplexity,
learning rate, batch plan, token throughput, RAM and observed CUDA memory.
Unavailable measurements are null. Records beyond the recovered checkpoint
are discarded on resume.

## Interpret losses and counts

- `step` (alias `completed_step`): successfully completed updates.
- `best_step` and `best_val_loss`: checkpoint selection during training.
- `val_loss` (alias `exported_val_loss`) and `test_loss`: measured on the
  serialized selected checkpoint. The selection loss may differ slightly.
- `final_val_loss`: validation loss at the final training update.
- `planned_steps` vs `step`: budget versus completed training.
- `train_tokens` vs `processed_tokens`: prepared train corpus size versus
  tokens actually processed.

See [RunResult](reference/pretraining.md#tritkit.RunResult).
