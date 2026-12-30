# Training and model planning

## Choose a model

```python
from tritkit import estimate, pretrain

plan = estimate("tiny")
print(plan.parameters, plan.training_base_bytes)
print(estimate(parameters="10M").model)

run = pretrain("./data", model="tiny", tokens="2M")
```

Pass a preset, custom `ModelConfig`, or parameter budget (not both a model
and a budget). Estimates use the target vocabulary; `run.params` is the final
count with the fitted tokenizer. The estimate of training base bytes does not
include activation memory or all allocator overhead.

| Preset | Width | Layers | Heads | Context | Target vocab |
| --- | ---: | ---: | ---: | ---: | ---: |
| nano | 256 | 2 | 4 | 256 | 4096 |
| micro | 256 | 4 | 4 | 512 | 8192 |
| tiny | 256 | 8 | 8 | 512 | 16384 |
| small | 512 | 5 | 8 | 1024 | 16384 |
| medium | 512 | 16 | 8 | 1024 | 16384 |
| large | 768 | 16 | 12 | 2048 | 32768 |
| xl | 1024 | 24 | 16 | 2048 | 32768 |
| xxl | 1536 | 32 | 24 | 2048 | 32768 |

A custom model needs an even head dimension for RoPE. The tokenizer
target must be between 259 and 65536 for pretraining.
Standard TQ1_0 export requires a width divisible by 256 and a ternary
group of 256; disable export for otherwise compatible custom shapes.

## Training options

```python
from tritkit import ModelConfig, TrainConfig, pretrain

run = pretrain(
    "./data",
    model=ModelConfig(d_model=256, n_heads=4, n_layers=4, block_size=512),
    train=TrainConfig(
        effective_batch=32,
        batch_size=8,
        lr=3e-4,
        seed=42,
        eval_interval=100,
        checkpoint_interval=200,
    ),
    tokens="5M",
)
```

- Effective batch size is invariant; microbatch size must divide it. Gradient
  accumulation and automatic memory pressure handling preserve the product.
- Budget arguments accept integers or whole-count decimal shorthand such as
  `"1.5M"` (development API). Auto corpus sizing is explained in
  [Data and tokenization](data.md).
- An update processes `effective_batch * block_size` tokens. The public
  `pretrain()` calculates `max_steps` from that and the token budget, replacing
  `TrainConfig.max_steps`. Warmup and evaluation volume may also be bounded
  for short runs.
- `sampling="epoch"` shuffles complete nonoverlapping context windows;
  `"random"` samples with replacement.
- CPU is FP32; eligible CUDA plans choose BF16, FP16 with gradient scaling,
  or FP32. Memory estimates and fallback are best-effort, not guarantees.
- `train=None` uses the automatic plan (seed 42); an explicit
  `TrainConfig()` uses its own defaults (seed 1337).

See [TrainConfig and ModelConfig](reference/configuration.md) for signatures
and every option, and [Adaptive quality](quality.md) for the default adaptive policy.
