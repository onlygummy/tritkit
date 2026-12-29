import subprocess
import sys
from pathlib import Path

import pytest
import torch

import tritkit
from tritkit.model import GPT


def test_public_api_import_does_not_load_torch():
    code = "import sys, tritkit; print('torch' in sys.modules, tritkit.__version__)"
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=Path(__file__).resolve().parents[1],
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"False {tritkit.__version__}"


def test_only_pretraining():
    for key in ("run", "detect", "FieldMapping", "MODES", "Detection"):
        assert not hasattr(tritkit, key)


@pytest.mark.parametrize("preset", tritkit.PRESETS)
def test_estimate(preset):
    info = tritkit.estimate(preset)
    with torch.device("meta"):
        model = GPT(info.model)
    assert model.num_params() == info.parameters
    assert (
        info.parameters
        == info.embeddings + info.attention + info.feed_forward + info.normalization
    )
    assert info.parameters == info.ternary_parameters + info.float_parameters


def test_budget():
    assert tritkit.estimate(parameters="10M").parameters == 9715968
    for args in [
        dict(parameters=0),
        dict(model="tiny", parameters="10M"),
        dict(model="abc"),
    ]:
        with pytest.raises(tritkit.ConfigError):
            tritkit.estimate(**args)


def test_cli_estimate(capsys):
    import json

    from tritkit.cli import main

    assert main(["estimate", "--parameters", "10M"]) == 0
    assert json.loads(capsys.readouterr().out)["parameters"] == 9715968
    with pytest.raises(SystemExit):
        main(["estimate", "--model", "tiny", "--parameters", "10M"])


def test_auto_microbatch():
    from tritkit.pretrain import training_plan

    _, nano = training_plan("nano", None, None)
    _, tiny = training_plan("tiny", None, None)
    assert tiny.batch_size < nano.batch_size
    assert tiny.effective_batch == nano.effective_batch
