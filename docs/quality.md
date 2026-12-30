# Adaptive quality

TritKit uses validation-driven decisions to manage a bounded token budget.
The policy does not select a new architecture, perform a hyperparameter search,
or optimize using the test partition.

## How the default policy works

1. Audit corpus filtering and fitted tokenizer statistics.
2. For sufficiently long runs with enough evaluation capacity, prepare
   validation and test splits toward the configured minimum number of fixed
   windows, subject to a bounded soft scanning limit. Enable adaptive
   evaluation only when at least 100 updates are scheduled and 32 complete
   fixed validation windows are actually evaluated under the default policy.
3. Adapt the evaluation interval within the configured cap. After the minimum
   training step, three eligible evaluations without a meaningful gain
   (loss improvement greater than 0.005) multiply the learning-rate schedule
   by 0.5.
4. After at most two reductions, another qualifying plateau triggers early
   stopping. Strict best validation loss selects the checkpoint, even for
   gains smaller than the plateau threshold. The test partition does not tune
   the schedule and is evaluated after checkpoint selection.

Short smoke runs and small validation sets keep the fixed schedule.
The controller state is saved with optimizer and RNG state.

```python
from tritkit import QualityConfig, TrainConfig, pretrain

run = pretrain(
    "./data",
    train=TrainConfig(quality=QualityConfig(early_stopping=False)),
    tokens=5_000_000,
)
print(run.stop_reason, run.step, run.planned_steps)
print(run.quality_report_path)
```

For a fixed-schedule baseline, set `QualityConfig(enabled=False)`.
Disabling early stopping alone still allows adaptive LR and evaluation.

## Compare models fairly

Use the same dataset revision, tokenizer, held-out windows, seed and
computational budget across runs. Report actual processed tokens and elapsed
time, not just the requested budget. Token loss and perplexity are useful
within comparable evaluations but do not establish instruction following or
factual correctness. Add task-specific held-out tests for your target language
or domain.

`quality_report.json` includes the automatic or explicit preparation target,
held-out preparation outcome, corpus counts and tokenizer density,
planned/completed updates, validation and test loss/perplexity, decisions,
stop reason, and diagnostic advice. Token-to-parameter ratios are heuristics,
not a guarantee of good quality.

See [QualityConfig](reference/configuration.md#tritkit.QualityConfig) and
[Checkpoints and metrics](checkpoints.md).
