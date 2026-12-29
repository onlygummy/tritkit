"""Plan a tied-embedding GPT without importing torch."""

import re
from dataclasses import dataclass, replace
from types import MappingProxyType

from .config import ModelConfig, TrainConfig
from .errors import ConfigError

PRESETS = MappingProxyType(
    {
        name: ModelConfig(
            d_model=d, n_layers=depth, n_heads=h, block_size=c, vocab_size=v
        )
        for name, d, depth, h, c, v in [
            ("nano", 256, 2, 4, 256, 4096),
            ("micro", 256, 4, 4, 512, 8192),
            ("tiny", 256, 8, 8, 512, 16384),
            ("small", 512, 5, 8, 1024, 16384),
            ("medium", 512, 16, 8, 1024, 16384),
            ("large", 768, 16, 12, 2048, 32768),
            ("xl", 1024, 24, 16, 2048, 32768),
            ("xxl", 1536, 32, 24, 2048, 32768),
        ]
    }
)


@dataclass(frozen=True)
class Estimate:
    """Analytical model-size estimate, using the target vocabulary.

    Attributes:
        model: The selected model configuration.
        parameters: Total parameter count.
        embeddings: Token embedding parameter count.
        attention: Attention projection parameter count.
        feed_forward: Feed-forward parameter count.
        normalization: Normalization parameter count.
        ternary_parameters: Parameters in projections eligible for ternary QAT.
        float_parameters: Remaining parameters.
        checkpoint_payload_bytes: Estimated quantized tensor payload in bytes,
            excluding file metadata.
        training_base_bytes: Estimated training base storage, excluding
            activations and allocator overhead.
        suggested_tokens: Heuristic token budget, not a quality guarantee.
    """

    model: ModelConfig
    parameters: int
    embeddings: int
    attention: int
    feed_forward: int
    normalization: int
    ternary_parameters: int
    float_parameters: int
    checkpoint_payload_bytes: int
    training_base_bytes: int
    suggested_tokens: int


def _count(m):
    d = m.d_model
    return (m.vocab_size + 2) * d + m.n_layers * (12 * d * d + 9 * d)


def _budget(value):
    match = re.fullmatch(r"([0-9]+)([KMB]?)", str(value).strip().upper())
    if not match or len(match[1]) > 18:
        raise ConfigError("Expected a parameter budget such as 10M")
    limit = int(match[1]) * {"": 1, "K": 1000, "M": 10**6, "B": 10**9}[match[2]]
    choices = []
    for m in PRESETS.values():
        d = m.d_model
        layers = (limit - (m.vocab_size + 2) * d) // (12 * d * d + 9 * d)
        if layers >= (1 if m == PRESETS["nano"] else 4):
            choices.append(replace(m, n_layers=min(layers, m.n_layers)))
    if not choices:
        raise ConfigError("Parameter budget below the smallest one-layer model")
    return max(choices, key=_count)


def estimate(
    model: str | ModelConfig | None = None,
    *,
    parameters: int | str | None = None,
    train: TrainConfig | None = None,
) -> Estimate:
    """Estimate using the target vocabulary. Training uses the fitted vocabulary.

    Args:
        model: Preset or custom model configuration; defaults to nano.
        parameters: Optional parameter budget such as "10M"; mutually
            exclusive with model.
        train: Optional training settings used to determine ternary grouping.

    Returns:
        Parameter counts, storage estimates and a suggested token budget.

    Raises:
        ConfigError: Invalid preset, parameter budget or model shape.
    """
    if parameters is not None:
        if model is not None:
            raise ConfigError("Choose either model or parameters")
        model = _budget(parameters)
    if model is None:
        model = PRESETS["nano"]
    if isinstance(model, str):
        if model not in PRESETS:
            raise ConfigError(f"Unknown preset. Choose from {', '.join(PRESETS)}")
        model = PRESETS[model]
    if not isinstance(model, ModelConfig):
        raise ConfigError("Expected a preset name or ModelConfig")
    if (model.d_model // model.n_heads) % 2:
        raise ConfigError("RoPE needs an even head dimension")
    train = train or TrainConfig()
    d, n, g = model.d_model, model.n_layers, train.ternary_group
    total = _count(model)
    matrices = [
        r * c for r, c in ((3 * d, d), (d, d), (4 * d, d), (d, 4 * d)) if c % g == 0
    ]
    if not matrices:
        raise ConfigError(
            "No ternary projections fit. Reduce ternary_group or increase d_model."
        )
    ternary = n * sum(matrices)
    payload = n * sum((x + 4) // 5 + 2 * (x // g) for x in matrices) + 2 * (
        total - ternary
    )
    return Estimate(
        model,
        total,
        d * model.vocab_size,
        4 * n * d * d,
        n * (8 * d * d + 5 * d),
        (4 * n + 2) * d,
        ternary,
        total - ternary,
        payload,
        16 * total,
        20 * total,
    )
