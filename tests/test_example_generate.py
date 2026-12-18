"""Coverage for the runnable `example/generate.py` entry point."""

import importlib.util
from pathlib import Path

import tritkit


def _load_example():
    path = (
        Path(__file__).resolve().parents[1] / "example" / "generate.py"
    )
    spec = importlib.util.spec_from_file_location("example_generate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_parser_defaults():
    args = _load_example().build_parser().parse_args([])
    assert args.prompt is None
    assert args.max_new_tokens == 64
    assert args.temperature == 0.0
    assert args.device == "cpu"


def test_main_calls_generate_and_prints_question_answer(monkeypatch, capsys):
    example = _load_example()
    seen = {}

    def fake_generate(checkpoint, prompt, **kwargs):
        seen["checkpoint"] = checkpoint
        seen["prompt"] = prompt
        seen.update(kwargs)
        return "red and blue"

    monkeypatch.setattr(tritkit, "generate", fake_generate)
    assert example.main(["What are colours?", "--max-new-tokens", "4"]) == 0

    out = capsys.readouterr().out
    assert "Q: What are colours?" in out
    assert "A: red and blue" in out
    assert seen["prompt"] == "What are colours?"
    assert seen["max_new_tokens"] == 4


def test_main_without_prompt_loops_until_blank_line(monkeypatch, capsys):
    example = _load_example()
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
    answers = iter(["What is a colour?", ""])

    def fake_input(prompt):
        prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr("builtins.input", fake_input)
    monkeypatch.setattr(tritkit, "Generator", FakeGenerator)
    assert example.main(["--max-new-tokens", "4"]) == 0

    out = capsys.readouterr().out
    assert out == "A: answer 1\n"
    assert prompts == ["ask> ", "ask> "]
    assert seen["init"] == 1
    assert seen["checkpoint"] == example.CHECKPOINT
    assert seen["questions"] == ["What is a colour?"]
    assert seen["options"]["max_new_tokens"] == 4


def test_main_reports_tritkit_errors_without_traceback(monkeypatch, capsys):
    example = _load_example()

    def fail(*args, **kwargs):
        raise tritkit.CheckpointError("no checkpoint")

    monkeypatch.setattr(tritkit, "generate", fail)
    assert example.main(["hello"]) == 1
    captured = capsys.readouterr()
    assert "error: no checkpoint" in captured.err
    assert captured.out == ""


def test_main_without_prompt_reports_generator_errors(monkeypatch, capsys):
    example = _load_example()

    def fail(*args, **kwargs):
        raise tritkit.CheckpointError("no checkpoint")

    monkeypatch.setattr(tritkit, "Generator", fail)
    assert example.main([]) == 1
    captured = capsys.readouterr()
    assert "error: no checkpoint" in captured.err
    assert captured.out == ""