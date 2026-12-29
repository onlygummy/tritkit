import numpy as np
import torch
from safetensors import safe_open
from torch import nn

from tritkit.training import resume


def _model() -> nn.Linear:
    torch.manual_seed(0)
    return nn.Linear(4, 2, bias=False)


def _stepped(model: nn.Linear):
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    model(torch.ones(3, 4)).sum().backward()
    optimizer.step()
    return optimizer


def _save(path, model, optimizer, *, step=250, fingerprint="fp"):
    resume.save(
        path,
        model,
        optimizer,
        step=step,
        train_rng=np.random.default_rng(5),
        eval_rng=np.random.default_rng(6),
        fingerprint=fingerprint,
    )


def test_step_and_optimizer_moments_come_back(tmp_path):
    model = _model()
    optimizer = _stepped(model)
    path = tmp_path / "resume.safetensors"
    _save(path, model, optimizer)

    fresh = _model()
    restored = torch.optim.AdamW(fresh.parameters(), lr=1e-2)
    loaded = resume.load(
        path, fresh, restored, expect_step=250, expect_fingerprint="fp"
    )

    assert loaded is not None and loaded.step == 250
    before = optimizer.state[list(model.parameters())[0]]["exp_avg"]
    after = restored.state[list(fresh.parameters())[0]]["exp_avg"]
    assert torch.equal(before, after)


def test_the_restored_optimizer_can_actually_step(tmp_path):
    model = _model()
    optimizer = _stepped(model)
    path = tmp_path / "resume.safetensors"
    _save(path, model, optimizer)

    fresh = _model()
    restored = torch.optim.AdamW(fresh.parameters(), lr=1e-2)
    assert resume.load(path, fresh, restored) is not None
    fresh(torch.ones(3, 4)).sum().backward()
    restored.step()


def test_a_state_from_another_step_or_fingerprint_is_refused(tmp_path):
    model = _model()
    optimizer = _stepped(model)
    path = tmp_path / "resume.safetensors"
    _save(path, model, optimizer, fingerprint="fp")

    fresh = _model()
    restored = torch.optim.AdamW(fresh.parameters(), lr=1e-2)
    assert resume.load(path, fresh, restored, expect_step=500) is None
    assert resume.load(path, fresh, restored, expect_fingerprint="other") is None
    assert restored.state == {}


def test_info_is_read_from_the_header_only(tmp_path):
    model = _model()
    optimizer = _stepped(model)
    path = tmp_path / "resume.safetensors"
    _save(path, model, optimizer, step=123, fingerprint="fp")
    info = resume.info(path)
    assert info is not None and info.step == 123 and info.fingerprint == "fp"


def test_info_is_none_for_missing_or_corrupt_files(tmp_path):
    assert resume.info(tmp_path / "none.safetensors") is None
    bad = tmp_path / "bad.safetensors"
    bad.write_bytes(b"nonsense")
    assert resume.info(bad) is None


def test_the_data_stream_continues_where_it_stopped(tmp_path):
    model = _model()
    optimizer = _stepped(model)
    train_rng = np.random.default_rng(5)
    train_rng.random(3)
    path = tmp_path / "resume.safetensors"
    resume.save(
        path,
        model,
        optimizer,
        step=1,
        train_rng=train_rng,
        eval_rng=np.random.default_rng(6),
        fingerprint="fp",
    )
    expected = train_rng.random()

    loaded = resume.load(path, model, optimizer)
    fresh = np.random.default_rng(999)
    resume.restore_streams(loaded, fresh, np.random.default_rng(0))
    assert fresh.random() == expected


def test_missing_and_corrupt_files_are_not_errors(tmp_path):
    model = _model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    assert resume.load(tmp_path / "none.safetensors", model, optimizer) is None
    bad = tmp_path / "resume.safetensors"
    bad.write_bytes(b"not safetensors")
    assert resume.load(bad, model, optimizer) is None


def test_discard_removes_the_file_and_is_harmless_when_absent(tmp_path):
    model = _model()
    optimizer = _stepped(model)
    path = tmp_path / "resume.safetensors"
    _save(path, model, optimizer)
    resume.discard(path)
    assert not path.exists()
    resume.discard(path)


def test_moments_are_stored_at_full_precision(tmp_path):
    model = _model()
    optimizer = _stepped(model)
    path = tmp_path / "resume.safetensors"
    _save(path, model, optimizer)
    with safe_open(str(path), framework="pt") as handle:
        assert handle.get_tensor("exp_avg.weight").dtype == torch.float32
