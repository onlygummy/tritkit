"""Validate Colab defaults without fetching data or running a long training job."""

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATASET = "aisingapore/WangchanLION-Curated"


@pytest.mark.parametrize(
    ("filename", "development"),
    [
        ("pretraining.ipynb", False),
        ("pretraining-dev.ipynb", True),
    ],
)
def test_colab_defaults(monkeypatch, filename, development):
    notebook = json.loads((ROOT / "colab" / filename).read_text(encoding="utf-8"))
    cells = notebook["cells"]
    code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]

    assert all(c["outputs"] == [] for c in cells if c["cell_type"] == "code")
    assert all("smoke-corpus.txt" not in source for source in code)
    assert "20,000,000" in "".join(cells[0]["source"])

    pretrain = Mock()
    dataset_config = Mock(return_value=object())
    monkeypatch.setitem(
        sys.modules,
        "tritkit",
        SimpleNamespace(pretrain=pretrain, DatasetConfig=dataset_config),
    )

    training = next(source for source in code if "run = pretrain(" in source)
    namespace = {}
    exec(compile(training, filename, "exec"), namespace)

    # Development supports separately sizing the prepared corpus; the release
    # notebook must remain compatible with the pinned v0.0.4 API.
    if development:
        dataset_config.assert_called_once_with(DATASET, corpus_tokens=20_000_000)
        pretrain.assert_called_once_with(dataset_config.return_value, tokens=20_000_000)
        assert "@main" in code[0]
    else:
        dataset_config.assert_not_called()
        pretrain.assert_called_once_with(DATASET, tokens=20_000_000)
        assert re.fullmatch(r"%pip install -q tritkit==\d+\.\d+\.\d+", code[0])

    # The remaining cells are executable Python, apart from the install magic.
    for source in code:
        if not source.startswith("%pip"):
            compile(source, filename, "exec")


def test_readme_colab_link_is_release_only():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    links = re.findall(r"https://colab\.research\.google\.com/github/[^)\s]+", readme)
    assert len(links) == 1
    assert re.fullmatch(
        r"https://colab\.research\.google\.com/github/onlygummy/tritkit/blob/"
        r"v\d+\.\d+\.\d+/colab/pretraining\.ipynb",
        links[0],
    )
