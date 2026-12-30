# Data and tokenization

## Supported sources

| Source | Expected format |
| --- | --- |
| TXT | One document per line, UTF-8 |
| JSONL | One object per line, with a `text` or `content` field |
| Parquet | A text column named `text` or `content` |
| Directory | Mixed supported files in that directory, not recursive |
| Hugging Face Hub | Dataset ID, streamed from the configured split |

```python
from tritkit import DatasetConfig, pretrain

source = DatasetConfig(
    "org/my-dataset",
    split="train",
    text_field="body",
    # revision="a-commit-sha",  # Pin the dataset revision for repeatability.
    corpus_tokens="5M",
)
run = pretrain(source, tokens="1M")
```

Check dataset licenses and privacy before training. The Hub split is the source
to read, not TritKit's held-out split. TritKit creates its own train, validation
and test partitions.

## Preparation and sampling

Text is normalized to NFC; empty or unusable records are skipped. Exact
deduplication uses a normalized case-folded, whitespace-collapsed hash.
The hash also assigns unique documents deterministically to partitions:
the first two hash buckets are validation and test, the remaining 98
are training. Actual ratios vary with the corpus and preparation limits.

The byte-level BPE tokenizer is fitted only on training text. The actual
vocabulary can be smaller than the target on short corpora. Token shards
are saved in the cache (default `.cache/tritkit/`), keyed by source and
preparation settings. Incomplete training windows are skipped by the
default epoch sampler.

## Automatic corpus sizing and token budgets

```python
from tritkit import pretrain

run = pretrain("aisingapore/WangchanLION-Curated", tokens="20M")
```

- `tokens` is the processed training budget. It rounds up to whole optimizer
  updates; omitted means train on the prepared train-corpus size.
- `corpus_tokens` is an optional target for the prepared training corpus.
  If omitted, TritKit targets the larger of one million and the requested
  training budget. For example, `tokens="20M"` automatically targets a
  20-million-token corpus. With neither argument, the target is one million.
- To intentionally reuse a smaller corpus over multiple passes, set
  `DatasetConfig(..., corpus_tokens="5M")` with `tokens="20M"`. The explicit
  target overrides automatic sizing; it does not change the training budget.
- Integers and equivalent shorthand use the same normalized values and cache
  identity. K/M/B are decimal multipliers; fractional shorthand is valid
  only if the result is a positive whole count (for example, `"1.5M"`).

!!! info "Development API"
    The released v0.0.5 package accepts integer token counts and uses a
    fixed preparation default. Install `main` to use auto sizing and shorthand.

Preparation can end below its target on source exhaustion, or exceed it
to collect held-out data. Larger corpus targets increase disk, bandwidth
and preparation time. For runs with enough planned updates and evaluation
capacity, the builder aims for sufficient fixed validation/test windows.
It stops extra scanning at a soft token limit once the minimum viable
splits and train target exist; a single document can overshoot this limit.
An imbalanced or exhausted source may still miss the desired held-out size.
Adaptive decisions remain disabled when validation evidence is insufficient.
The quality report includes preparation targets, mode, cache target and
held-out preparation outcome.

To compare training budgets, keep the actual corpus, tokenizer and held-out
windows fixed; use explicit settings and check the report because a short
run and a long run may request different held-out preparation targets.
Old interrupted runs should use their original revision if the new policy
would change the corpus identity.

## Filtering

`thai=True` applies a Thai text heuristic (length and Thai character fraction)
and can combine instruction/input/output fields when no text field is found.
It is optional; do not enable it for unrelated languages.

The default conservative quality filter removes embedded control characters
and unusually long single-character repetitions that dominate the document.
Set `quality_filter="audit"` to count these signals without extra rejection.
Exact deduplication and normalization still apply. This is not semantic
deduplication or factual-quality scoring.

See [DatasetConfig](reference/configuration.md#tritkit.DatasetConfig) and
[Adaptive quality](quality.md).
