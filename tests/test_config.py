from pathlib import Path

import pytest

from tritkit.config import Config, ModelConfig, TrainConfig
from tritkit.data.fields import FieldMapping
from tritkit.errors import ConfigError


def test_defaults_are_the_small_ternary_model():
    cfg = Config()
    assert cfg.model.d_model == 128
    assert cfg.model.n_heads == 4
    assert cfg.model.n_layers == 4
    assert cfg.model.block_size == 256
    assert cfg.model.vocab_size == 4096
    assert cfg.train.max_steps == 10000
    assert cfg.train.ternary_group == 128
    assert cfg.train.quantize is True
    assert cfg.train.resume is True
    assert cfg.train.progress is True
    assert cfg.output == Path("runs")
    assert cfg.export == ("gguf",)
    assert cfg.fields == FieldMapping()


def test_model_config_requires_d_model_divisible_by_heads():
    with pytest.raises(ConfigError):
        ModelConfig(d_model=10, n_heads=4)


@pytest.mark.parametrize("kwargs", [
    {"d_model": 0},
    {"n_heads": 0},
    {"n_layers": 0},
    {"block_size": 1},
    {"dropout": 1.0},
    {"dropout": -0.1},
    {"vocab_size": 3},
])
def test_invalid_model_values_are_rejected(kwargs):
    with pytest.raises(ConfigError):
        ModelConfig(**kwargs)


def test_batch_must_divide_the_effective_batch():
    with pytest.raises(ConfigError):
        TrainConfig(effective_batch=30, batch_size=8)


@pytest.mark.parametrize("kwargs", [
    {"effective_batch": 0},
    {"batch_size": 0},
    {"lr": 0},
    {"min_lr_ratio": 1.5},
    {"warmup_steps": -1},
    {"max_steps": 0},
    {"weight_decay": -0.1},
    {"grad_clip": 0},
    {"eval_interval": 0},
    {"eval_batches": 0},
    {"checkpoint_interval": 0},
    {"ce_chunk": -1},
])
def test_invalid_train_values_are_rejected(kwargs):
    with pytest.raises(ConfigError):
        TrainConfig(**kwargs)


@pytest.mark.parametrize("group", [0, -8, 96, 100])
def test_ternary_group_must_be_a_positive_power_of_two(group):
    with pytest.raises(ConfigError):
        TrainConfig(ternary_group=group)


@pytest.mark.parametrize("group", [1, 2, 16, 64, 128, 256])
def test_power_of_two_ternary_groups_are_accepted(group):
    assert TrainConfig(ternary_group=group).ternary_group == group


def test_export_is_normalised_to_a_tuple_and_validated():
    cfg = Config(export=["gguf", "onnx"])
    assert cfg.export == ("gguf", "onnx")

    with pytest.raises(ConfigError):
        Config(export=("pt",))

    with pytest.raises(ConfigError):
        Config(export=("gguf", "gguf"))


def test_output_is_coerced_to_a_path():
    cfg = Config(output="somewhere")
    assert cfg.output == Path("somewhere")


def test_fields_must_be_a_field_mapping():
    mapping = FieldMapping(question="problem", answer="solution")
    assert Config(fields=mapping).fields == mapping

    with pytest.raises(ConfigError):
        Config(fields={"question": "problem"})
