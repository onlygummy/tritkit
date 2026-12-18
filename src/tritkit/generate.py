"""Generate text from a trained checkpoint.

This module stays free of top-level torch imports so importing `tritkit`
remains lightweight; generation pays the torch import only when called.
"""

from __future__ import annotations

from pathlib import Path

from .data.detect import MODES
from .data.tokenizer import ASSISTANT, END, USER
from .errors import ConfigError


def _prompt_ids(tokenizer, mode: str, prompt: str) -> list[int]:
    """Turn a user prompt into the token layout used by the training mode."""
    if mode == "pretraining":
        return tokenizer.encode(prompt)
    return (
        [tokenizer.special(USER)]
        + tokenizer.encode(prompt)
        + [tokenizer.special(ASSISTANT)]
    )


def _pick_token(logits, temperature: float, top_k: int | None,
                generator) -> int:
    import torch

    if temperature <= 0:
        return int(torch.argmax(logits).item())
    scaled = logits / temperature
    if top_k is not None and top_k < scaled.numel():
        cutoff = torch.topk(scaled, top_k).values[-1]
        scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))
    probs = torch.softmax(scaled, dim=-1)
    return int(torch.multinomial(probs, 1, generator=generator).item())


def _validate_prompt(prompt: str) -> None:
    if not isinstance(prompt, str):
        raise ConfigError("prompt must be a string")


def _validate_options(max_new_tokens: int, temperature: float,
                      top_k: int | None) -> None:
    if max_new_tokens < 0:
        raise ConfigError(
            f"max_new_tokens must be zero or positive, got {max_new_tokens}"
        )
    if temperature < 0:
        raise ConfigError(
            f"temperature must be zero or positive, got {temperature}"
        )
    if top_k is not None and top_k < 1:
        raise ConfigError(f"top_k must be at least 1, got {top_k}")


class Generator:
    """A checkpoint loaded once, ready to answer independent questions.

    `generate()` builds one internally for a single prompt. Reuse this object
    when asking several prompts so the checkpoint is loaded only once. Each
    call treats its prompt as a fresh request; earlier prompts are not kept as
    context.
    """

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_k: int | None = None,
        seed: int | None = None,
        device: str = "cpu",
    ) -> None:
        _validate_options(max_new_tokens, temperature, top_k)

        from .training.checkpoint import load as load_checkpoint

        ckpt = load_checkpoint(Path(checkpoint), device=device)
        mode = ckpt.mode or "instruction"
        if mode not in MODES:
            raise ConfigError(
                f"checkpoint has unknown mode {mode!r}; expected one of: "
                f"{', '.join(MODES)}"
            )
        self._tokenizer = ckpt.tokenizer
        self._model = ckpt.model
        self._model.eval()
        self._mode = mode
        self._block_size = ckpt.model_config.block_size
        self._stop_id = ckpt.tokenizer.special(END)
        self._max_new_tokens = max_new_tokens
        self._temperature = temperature
        self._top_k = top_k
        self._seed = seed
        self._device = device

    def __call__(self, prompt: str = "") -> str:
        """Return an answer for one prompt, independent of earlier calls."""
        _validate_prompt(prompt)
        if self._max_new_tokens == 0:
            return ""

        tokenizer = self._tokenizer
        tokens = _prompt_ids(tokenizer, self._mode, prompt)
        if not tokens:
            raise ConfigError("prompt is empty; provide text to condition on")

        import torch

        device_obj = torch.device(self._device)
        generator = None
        if self._seed is not None and self._temperature > 0:
            generator = torch.Generator(device=device_obj)
            generator.manual_seed(self._seed)

        generated: list[int] = []
        with torch.no_grad():
            for _ in range(self._max_new_tokens):
                window = tokens[-self._block_size:]
                input_ids = torch.tensor(
                    [window], dtype=torch.long, device=device_obj
                )
                logits, _ = self._model(input_ids)
                next_id = _pick_token(
                    logits[0, -1], self._temperature, self._top_k, generator
                )
                if next_id == self._stop_id:
                    break
                tokens.append(next_id)
                generated.append(next_id)
        return tokenizer.decode(generated).strip()


def generate(
    checkpoint: str | Path,
    prompt: str = "",
    *,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    top_k: int | None = None,
    seed: int | None = None,
    device: str = "cpu",
) -> str:
    """Generate a continuation from a checkpoint.

    The prompt layout comes from the mode recorded in the checkpoint:
    `pretraining` continues the prompt as a plain stream, while the other
    modes wrap it as `USER prompt ASSISTANT` and stop at the `END` token.
    Checkpoints created before the mode was recorded fall back to
    `instruction`.

    `temperature=0` is greedy decoding. A positive temperature samples; pass
    `seed` for reproducible samples and `top_k` to restrict the candidates.
    For several independent prompts, reuse `Generator` so the checkpoint is
    loaded once.
    """
    _validate_prompt(prompt)
    return Generator(
        checkpoint,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        seed=seed,
        device=device,
    )(prompt)
