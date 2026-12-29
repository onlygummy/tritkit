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
    corpus_tokens=5_000_000,
)
run = pretrain(source, tokens=1_000_000)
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

## Two independent budgets

- `DatasetConfig(corpus_tokens=...)` controls the *preparation target* for
  train tokens (default 1 million). Preparation may end below the target if
  the source is exhausted or read further to fill held-out data.
- `pretrain(tokens=...)` controls *processed training tokens*, rounded to
  a full update; omitted means use the prepared train size. The same corpus
  can be visited over multiple epochs.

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
