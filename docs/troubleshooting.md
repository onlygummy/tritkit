# Troubleshooting

| Symptom | What to check |
| --- | --- |
| Import fails | Python 3.12+ and correct environment; install matching development revision for these docs. |
| No CUDA device | Confirm PyTorch CUDA build, driver, runtime and free VRAM. CPU training is supported. |
| Out of memory | Start with a smaller preset or shorter context; use a smaller divisible microbatch, or reduce effective batch for a new run. |
| Insufficient data/windows | Add diverse, unique text and increase corpus preparation target; use shorter context for a tiny experiment. |
| Resume identity mismatch | Restore matching code/data/settings/device type or choose a new output directory. |
| TQ1_0 export rejected | Use a built-in preset or compatible width divisible by 256 and `ternary_group=256`; or set `export=()`. |
| Poor generations | A smoke run is not enough to train a language model; inspect held-out results, data quality, and actual processed tokens. |
| Adaptive policy inactive | Check minimum updates, available fixed validation windows and configuration in the quality report. |

Catch expected library errors with the public hierarchy:

```python
from tritkit import TritkitError, pretrain

try:
    run = pretrain("./data", model="nano")
except TritkitError as exc:
    print(f"Training failed: {exc}")
```

See the [error API](reference/errors.md). When opening an issue, include
the commit or package version, Python version, OS, device, config, and
relevant error text. Remove private dataset paths, access tokens and contents.

[Report an issue](https://github.com/onlygummy/tritkit/issues)
