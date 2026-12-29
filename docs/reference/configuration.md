# Configuration API

All configuration classes are frozen dataclasses. See
[data](../data.md), [training](../training.md) and [quality](../quality.md)
for examples and constraints.

::: tritkit.DatasetConfig
    options:
      members: [source, split, text_field, revision, thai, corpus_tokens, quality_filter]

::: tritkit.ModelConfig
    options:
      members: [d_model, n_heads, n_layers, block_size, dropout, vocab_size]

::: tritkit.TrainConfig
    options:
      members: [effective_batch, batch_size, lr, min_lr_ratio, warmup_steps, max_steps, weight_decay, grad_clip, eval_interval, eval_batches, checkpoint_interval, seed, sampling, quality, ce_chunk, resume, progress, ternary_group]

::: tritkit.QualityConfig
    options:
      members: [enabled, min_steps, min_eval_windows, patience, min_delta, lr_factor, max_lr_reductions, early_stopping]

::: tritkit.Config
    options:
      members: [model, train, output, export]
