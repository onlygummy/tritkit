from dataclasses import replace

import numpy as np
import pytest
import torch

from tritkit import ModelConfig, TrainConfig
from tritkit.training import engine, optimize, resources

CPU = resources.CpuProbe(physical=2, logical=2, ram_total_gb=16, ram_avail_gb=8)
MODEL = ModelConfig(d_model=16, n_heads=2, block_size=8, n_layers=1)
CFG = TrainConfig(effective_batch=4, batch_size=2)


def _plan():
    return resources.plan_for(CPU, effective_batch=4, batch_size=2)


def _fake_batch(data, size, starts, device):
    x = torch.tensor(starts, dtype=torch.float32).reshape(-1, 1) / 10
    return x, x


def _loss(model, x, y, cfg, plan):
    return model(x).square().mean()


class _FakeScaler:
    """CPU stand-in for CUDA AMP: skip the first step, then execute normally."""

    def __init__(self, *, always_skip=False):
        self.rate = 16.0
        self.always_skip = always_skip
        self.attempts = 0

    def scale(self, loss):
        return loss * self.rate

    def unscale_(self, optimizer):
        for group in optimizer.param_groups:
            for param in group["params"]:
                param.grad.div_(self.rate)

    def get_scale(self):
        return self.rate

    def step(self, optimizer):
        self.attempts += 1
        if not self.always_skip and self.attempts > 1:
            optimizer.step()

    def update(self):
        if self.always_skip or self.attempts == 1:
            self.rate /= 2

    def state_dict(self):
        return {"scale": self.rate}

    def load_state_dict(self, state):
        self.rate = state["scale"]


@pytest.mark.parametrize("always_skip", [False, True])
def test_fp16_skips_do_not_count_as_completed_updates(monkeypatch, always_skip):
    # Exercise optimizer logic on CPU without claiming CUDA numerical coverage.
    plan = replace(_plan(), device="cuda", dtype="fp16")
    scaler = _FakeScaler(always_skip=always_skip)
    monkeypatch.setattr(torch.amp, "GradScaler", lambda device: scaler)
    monkeypatch.setattr(engine, "FP16_OVERFLOW_RETRIES", 2)
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    original_step = optimizer.step
    steps = []
    attempts = []

    def step():
        steps.append(1)
        original_step()

    def batch(data, size, starts, device):
        attempts.extend(starts.tolist())
        return _fake_batch(data, size, starts, device)

    monkeypatch.setattr(optimizer, "step", step)
    monkeypatch.setattr(engine, "windows", batch)
    monkeypatch.setattr(engine, "loss_for", _loss)
    data = np.arange(100, dtype=np.uint16)
    _, adjusted = engine.train_step(
        model, optimizer, data, MODEL, CFG, plan, "cpu", np.random.default_rng(42)
    )
    expected_attempts = 3 if always_skip else 2
    assert len(attempts) == 4 * expected_attempts
    for i in range(1, expected_attempts):
        assert attempts[:4] == attempts[i * 4 : (i + 1) * 4]
    assert len(steps) == 1
    assert adjusted.dtype == ("fp32" if always_skip else "fp16")
    assert optimize.fp16_fallback(optimizer) is always_skip
    assert optimize.scaler_state(optimizer)["scale"] == scaler.rate


def test_optimizer_oom_is_not_retried(monkeypatch):
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    monkeypatch.setattr(engine, "windows", _fake_batch)
    monkeypatch.setattr(engine, "loss_for", _loss)
    calls = []

    def partially_mutate_and_fail():
        calls.append(1)
        with torch.no_grad():
            model.weight.add_(1)
        raise RuntimeError("CUDA out of memory after mutation")

    monkeypatch.setattr(optimizer, "step", partially_mutate_and_fail)
    with pytest.raises(engine.MemoryExhausted, match="cannot safely retry"):
        engine.train_step(
            model,
            optimizer,
            np.arange(100),
            MODEL,
            CFG,
            _plan(),
            "cpu",
            np.random.default_rng(42),
        )
    assert len(calls) == 1


def test_validation_retries_only_the_failed_window_slice(monkeypatch):
    model = torch.nn.Linear(1, 1)
    starts = np.array([3, 5, 7, 9, 11])
    successful = []

    def fake_eval(model, data, model_cfg, cfg, plan, device, starts):
        if len(starts) > 2:
            raise RuntimeError("out of memory")
        successful.extend(starts.tolist())
        return starts.mean().item()

    monkeypatch.setattr(engine, "_eval_loss", fake_eval)
    adjusted_plan = replace(_plan(), batch_size=4, grad_accum=1)
    actual = engine.evaluate_starts(
        model, np.arange(100), MODEL, CFG, adjusted_plan, "cpu", starts
    )
    assert actual == pytest.approx(starts.mean())
    assert successful == starts.tolist()
    assert model.training


def test_validation_restores_training_mode_on_error(monkeypatch):
    model = torch.nn.Linear(1, 1)

    def oom(*args):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(engine, "_eval_loss", oom)
    with pytest.raises(engine.MemoryExhausted):
        engine.evaluate_starts(
            model, np.arange(100), MODEL, CFG, _plan(), "cpu", np.array([1, 2])
        )
    assert model.training


def test_fp32_nonfinite_loss_does_not_update(monkeypatch):
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    before = model.weight.detach().clone()
    monkeypatch.setattr(engine, "windows", _fake_batch)
    monkeypatch.setattr(
        engine, "loss_for", lambda model, *args: model.weight.sum() * float("inf")
    )
    with pytest.raises(FloatingPointError, match="nonfinite training loss"):
        engine.train_step(
            model,
            optimizer,
            np.arange(100),
            MODEL,
            CFG,
            _plan(),
            "cpu",
            np.random.default_rng(42),
        )
    torch.testing.assert_close(model.weight, before)
    assert not optimizer.state


def test_fp16_nonfinite_gradient_backs_off_before_step(monkeypatch):
    class BadGradient(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            return value.sum()

        @staticmethod
        def backward(ctx, grad):
            return torch.full((2, 1), float("inf"))

    class Scaler(_FakeScaler):
        def step(self, optimizer):
            self.attempts += 1
            optimizer.step()

        def update(self, new_scale=None):
            if new_scale is not None:
                self.rate = new_scale

        def get_backoff_factor(self):
            return 0.5

    plan = replace(_plan(), device="cuda", dtype="fp16")
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    scaler = Scaler()
    calls = []

    def loss(model, x, y, cfg, plan):
        calls.append(1)
        if len(calls) == 1:
            return BadGradient.apply(model(x))
        return _loss(model, x, y, cfg, plan)

    monkeypatch.setattr(torch.amp, "GradScaler", lambda device: scaler)
    monkeypatch.setattr(engine, "windows", _fake_batch)
    monkeypatch.setattr(engine, "loss_for", loss)
    engine.train_step(
        model,
        optimizer,
        np.arange(100),
        MODEL,
        CFG,
        plan,
        "cpu",
        np.random.default_rng(42),
    )
    assert scaler.attempts == 1
    assert scaler.get_scale() == 8.0
    assert len(calls) == 4
    assert torch.isfinite(model.weight).all()
