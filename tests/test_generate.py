"""Tests for the public `tritkit.generate()` API."""

import types

import pytest
import torch

import tritkit
from tritkit.config import ModelConfig
from tritkit.data.tokenizer import ASSISTANT, END, USER, CharTokenizer
from tritkit.errors import ConfigError
from tritkit.training import checkpoint as checkpoint_mod


def _tokenizer() -> CharTokenizer:
    return CharTokenizer(sorted(set("hi!") | set(USER + ASSISTANT + END)))


class FakeModel:
    def __init__(self, vocab_size: int, choices: list[int]) -> None:
        self.vocab_size = vocab_size
        self.choices = list(choices)
        self.calls: list[list[int]] = []
        self.eval_called = False

    def eval(self):
        self.eval_called = True
        return self

    def __call__(self, ids):
        self.calls.append(ids.tolist()[0])
        logits = torch.zeros((ids.shape[0], ids.shape[1], self.vocab_size))
        choice = self.choices[min(len(self.calls) - 1, len(self.choices) - 1)]
        logits[0, -1, choice] = 10.0
        return logits, None


class UniformModel:
    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = vocab_size

    def eval(self):
        return self

    def __call__(self, ids):
        return torch.zeros(
            (ids.shape[0], ids.shape[1], self.vocab_size)
        ), None


def _install_checkpoint(monkeypatch, tokenizer, model, mode="instruction",
                        block_size=8):
    cfg = ModelConfig(
        vocab_size=tokenizer.vocab_size, d_model=8, n_heads=2, n_layers=1,
        block_size=block_size, dropout=0.0,
    )
    ckpt = types.SimpleNamespace(
        model=model, model_config=cfg, tokenizer=tokenizer,
        mode=mode, step=1, val_loss=1.0,
    )
    monkeypatch.setattr(
        checkpoint_mod, "load", lambda path, device="cpu": ckpt
    )
    return ckpt


def test_generate_wraps_instruction_prompt_and_stops_at_end(monkeypatch):
    tokenizer = _tokenizer()
    model = FakeModel(
        tokenizer.vocab_size,
        [tokenizer.stoi["!"], tokenizer.special(END)],
    )
    _install_checkpoint(monkeypatch, tokenizer, model, mode="instruction")

    result = tritkit.generate("ignored.safetensors", "hi", max_new_tokens=5)

    assert result == "!"
    assert model.eval_called
    assert model.calls[0] == (
        [tokenizer.special(USER)]
        + tokenizer.encode("hi")
        + [tokenizer.special(ASSISTANT)]
    )
    assert len(model.calls) == 2


def test_generate_pretraining_uses_the_raw_prompt(monkeypatch):
    tokenizer = _tokenizer()
    model = FakeModel(
        tokenizer.vocab_size,
        [tokenizer.stoi["!"], tokenizer.special(END)],
    )
    _install_checkpoint(monkeypatch, tokenizer, model, mode="pretraining")

    result = tritkit.generate("ignored.safetensors", "hi", max_new_tokens=5)

    assert result == "!"
    assert model.calls[0] == tokenizer.encode("hi")


def test_legacy_checkpoint_without_mode_falls_back_to_instruction(monkeypatch):
    tokenizer = _tokenizer()
    model = FakeModel(tokenizer.vocab_size, [tokenizer.special(END)])
    _install_checkpoint(monkeypatch, tokenizer, model, mode=None)

    tritkit.generate("ignored.safetensors", "hi", max_new_tokens=2)

    assert model.calls[0] == (
        [tokenizer.special(USER)]
        + tokenizer.encode("hi")
        + [tokenizer.special(ASSISTANT)]
    )


def test_generator_loads_checkpoint_once_and_answers_independently(monkeypatch):
    tokenizer = _tokenizer()
    bang = tokenizer.stoi["!"]
    stop = tokenizer.special(END)
    model = FakeModel(tokenizer.vocab_size, [bang, stop, bang, stop])
    _install_checkpoint(monkeypatch, tokenizer, model, mode="instruction")
    installed = checkpoint_mod.load
    loads = []

    def counting_load(path, device="cpu"):
        loads.append(path)
        return installed(path, device)

    monkeypatch.setattr(checkpoint_mod, "load", counting_load)
    generator = tritkit.Generator("ignored.safetensors", max_new_tokens=5)

    first = generator("hi")
    second = generator("hi")

    assert first == "!" and second == "!"
    assert len(loads) == 1
    assert model.calls[0] == model.calls[2]
    assert len(model.calls) == 4


def test_generator_resets_seed_for_each_question(monkeypatch):
    tokenizer = _tokenizer()
    model = UniformModel(tokenizer.vocab_size)
    _install_checkpoint(monkeypatch, tokenizer, model)
    generator = tritkit.Generator(
        "ignored.safetensors", max_new_tokens=4, temperature=1.0, seed=42
    )

    assert generator("hi") == generator("hi")


def test_generate_rejects_an_unknown_checkpoint_mode(monkeypatch):
    tokenizer = _tokenizer()
    model = FakeModel(tokenizer.vocab_size, [tokenizer.special(END)])
    _install_checkpoint(monkeypatch, tokenizer, model, mode="nope")

    with pytest.raises(ConfigError) as caught:
        tritkit.generate("ignored.safetensors", "hi", max_new_tokens=2)

    assert "checkpoint has unknown mode 'nope'" in str(caught.value)


def test_generate_respects_max_new_tokens_and_crops_context(monkeypatch):
    tokenizer = _tokenizer()
    bang = tokenizer.stoi["!"]
    model = FakeModel(tokenizer.vocab_size, [bang])
    _install_checkpoint(
        monkeypatch, tokenizer, model, mode="instruction", block_size=5
    )

    result = tritkit.generate("ignored.safetensors", "hi", max_new_tokens=2)

    assert result == "!!"
    assert [len(call) for call in model.calls] == [4, 5]


def test_seeded_sampling_is_reproducible(monkeypatch):
    tokenizer = _tokenizer()
    first_model = UniformModel(tokenizer.vocab_size)
    _install_checkpoint(monkeypatch, tokenizer, first_model)

    first = tritkit.generate(
        "ignored.safetensors", "hi", max_new_tokens=4,
        temperature=1.0, seed=42,
    )

    second_model = UniformModel(tokenizer.vocab_size)
    _install_checkpoint(monkeypatch, tokenizer, second_model)
    second = tritkit.generate(
        "ignored.safetensors", "hi", max_new_tokens=4,
        temperature=1.0, seed=42,
    )
    assert first == second


@pytest.mark.parametrize("options", [
    {"max_new_tokens": -1},
    {"temperature": -0.1},
    {"top_k": 0},
])
def test_generate_rejects_invalid_options(monkeypatch, options):
    tokenizer = _tokenizer()
    model = FakeModel(tokenizer.vocab_size, [tokenizer.special(END)])
    _install_checkpoint(monkeypatch, tokenizer, model)

    with pytest.raises(ConfigError):
        tritkit.generate("ignored.safetensors", "hi", **options)


def test_empty_pretraining_prompt_is_rejected(monkeypatch):
    tokenizer = _tokenizer()
    model = FakeModel(tokenizer.vocab_size, [tokenizer.special(END)])
    _install_checkpoint(monkeypatch, tokenizer, model, mode="pretraining")

    with pytest.raises(ConfigError):
        tritkit.generate("ignored.safetensors", "", max_new_tokens=2)


def test_zero_new_tokens_returns_an_empty_string(monkeypatch):
    tokenizer = _tokenizer()
    model = FakeModel(tokenizer.vocab_size, [tokenizer.special(END)])
    _install_checkpoint(monkeypatch, tokenizer, model)

    assert tritkit.generate(
        "ignored.safetensors", "hi", max_new_tokens=0
    ) == ""
