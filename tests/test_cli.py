"""Tests for the `tritkit` command line package."""

import types
from pathlib import Path

import pytest

from tritkit import __version__
from tritkit.cli import commands, main
from tritkit.cli.parser import build_parser
from tritkit.errors import DataError


def test_pretrain_dispatch(monkeypatch, capsys):
    seen = {}

    def fake(dataset, **kwargs):
        seen.update(kwargs, dataset=dataset)
        return types.SimpleNamespace(checkpoint=Path("out/model"))

    monkeypatch.setattr(commands, "pretrain", fake)
    assert (
        main(["pretrain", "--dataset", "org/data", "--tokens", "2M", "--no-resume"])
        == 0
    )
    assert seen["dataset"].source == "org/data"
    assert seen["tokens"] == 2_000_000
    assert not seen["train"].resume
    assert str(Path("out") / "model") in capsys.readouterr().out


def test_parser_generate_defaults_and_flags():
    args = build_parser().parse_args(["generate", "ckpt.safetensors"])
    assert args.checkpoint == Path("ckpt.safetensors")
    assert args.prompt is None
    assert args.max_new_tokens == 64
    assert args.temperature == 0.0
    assert args.top_k is None
    assert args.seed is None
    assert args.device == "cpu"
    assert args.handler is commands.generate_command

    parsed = build_parser().parse_args(
        [
            "generate",
            "ckpt.safetensors",
            "What is a colour?",
            "--max-new-tokens",
            "7",
            "--temperature",
            "0.5",
        ]
    )
    assert parsed.prompt == "What is a colour?"
    assert parsed.max_new_tokens == 7
    assert parsed.temperature == 0.5


@pytest.mark.parametrize(
    "argv",
    [
        ["pretrain", "--dataset", "data", "--mode", "instruction"],
        ["generate", "ckpt.safetensors", "--mode", "instruction"],
    ],
)
def test_mode_flag_is_not_exposed(argv):
    with pytest.raises(SystemExit):
        build_parser().parse_args(argv)


def test_generate_command_prints_only_the_answer(monkeypatch, capsys):
    seen = {}

    def fake_generate(checkpoint, prompt="", **kwargs):
        seen["checkpoint"] = checkpoint
        seen["prompt"] = prompt
        seen.update(kwargs)
        return "blue"

    monkeypatch.setattr(commands, "generate", fake_generate)
    code = main(
        [
            "generate",
            "ckpt.safetensors",
            "What is a colour?",
            "--max-new-tokens",
            "7",
            "--temperature",
            "0.5",
            "--top-k",
            "3",
            "--seed",
            "1",
            "--device",
            "cpu",
        ]
    )
    assert code == 0
    assert capsys.readouterr().out == "blue\n"
    assert seen["checkpoint"] == Path("ckpt.safetensors")
    assert seen["prompt"] == "What is a colour?"
    assert "mode" not in seen
    assert seen["max_new_tokens"] == 7
    assert seen["temperature"] == 0.5
    assert seen["top_k"] == 3
    assert seen["seed"] == 1
    assert seen["device"] == "cpu"


def test_generate_command_without_prompt_loops_until_blank_line(
    monkeypatch,
    capsys,
):
    seen = {"init": 0, "questions": []}

    class FakeGenerator:
        def __init__(self, checkpoint, **kwargs):
            seen["init"] += 1
            seen["checkpoint"] = checkpoint
            seen["options"] = kwargs

        def __call__(self, prompt):
            seen["questions"].append(prompt)
            return f"answer {len(seen['questions'])}"

    prompts = []
    answers = iter(["What is a colour?", "   ", "never asked"])

    def fake_input(prompt):
        prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr("builtins.input", fake_input)
    monkeypatch.setattr(commands, "Generator", FakeGenerator)
    code = main(
        [
            "generate",
            "ckpt.safetensors",
            "--max-new-tokens",
            "7",
            "--temperature",
            "0.5",
            "--top-k",
            "3",
            "--seed",
            "1",
            "--device",
            "cpu",
        ]
    )

    assert code == 0
    assert capsys.readouterr().out == "A: answer 1\n"
    assert prompts == ["ask> ", "ask> "]
    assert seen["init"] == 1
    assert seen["checkpoint"] == Path("ckpt.safetensors")
    assert seen["questions"] == ["What is a colour?"]
    assert seen["options"] == {
        "max_new_tokens": 7,
        "temperature": 0.5,
        "top_k": 3,
        "seed": 1,
        "device": "cpu",
    }


def test_generate_command_without_prompt_exits_on_eof(monkeypatch, capsys):
    class FakeGenerator:
        def __init__(self, checkpoint, **kwargs):
            pass

        def __call__(self, prompt):
            raise AssertionError("no question should be generated on EOF")

    def eof(prompt):
        raise EOFError

    monkeypatch.setattr("builtins.input", eof)
    monkeypatch.setattr(commands, "Generator", FakeGenerator)

    assert main(["generate", "ckpt.safetensors"]) == 0
    assert capsys.readouterr().out == ""


def test_tritkit_errors_return_1_without_traceback(monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise DataError("no input data")

    monkeypatch.setattr(commands, "pretrain", fail)
    assert main(["pretrain", "--dataset", "data"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "error: no input data" in captured.err


def test_keyboard_interrupt_returns_130(monkeypatch, capsys):
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(commands, "pretrain", interrupt)
    assert main(["pretrain", "--dataset", "data"]) == 130
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "stopped" in captured.err


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as caught:
        main(["--version"])
    assert caught.value.code == 0
    assert f"tritkit {__version__}" in capsys.readouterr().out


def test_module_entrypoint_prints_version():
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-m", "tritkit", "--version"],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0
    assert f"tritkit {__version__}" in result.stdout
