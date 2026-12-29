import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from tritkit.config import ModelConfig, TrainConfig
from tritkit.data.tokenizer import BPETokenizer
from tritkit.errors import CheckpointError, OutOfMemoryError
from tritkit.model import GPT, quantize
from tritkit.training import engine, loop, loss, resources, resume
from tritkit.training.checkpoint import metadata as checkpoint_metadata
from tritkit.training.optimize import make_optimizer

MODEL_CFG = ModelConfig(
    vocab_size=259,
    d_model=16,
    n_heads=2,
    n_layers=1,
    block_size=8,
    dropout=0.0,
)


def train_cfg(**overrides):
    base = dict(
        effective_batch=2,
        batch_size=2,
        lr=1e-2,
        warmup_steps=0,
        max_steps=2,
        eval_interval=5,
        eval_batches=1,
        checkpoint_interval=5,
        seed=0,
        ce_chunk=8,
        ternary_group=16,
    )
    base.update(overrides)
    return TrainConfig(**base)


def plan_for(cfg):
    return resources.plan_for(
        resources.CpuProbe(1, 1, 4.0, 2.0),
        None,
        effective_batch=cfg.effective_batch,
        batch_size=cfg.batch_size,
    )


def token_data(seed=0, size=160):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 16, size=size).astype(np.uint16)


def fit_args(tmp_path, cfg):
    data = token_data()
    return dict(
        model_cfg=MODEL_CFG,
        cfg=cfg,
        plan=plan_for(cfg),
        tokenizer=BPETokenizer.train("text", 259),
        train_data=data,
        val_data=token_data(1),
        checkpoint_path=tmp_path / "checkpoint.safetensors",
        best_path=tmp_path / "best.safetensors",
        resume_path=tmp_path / "resume.safetensors",
        fingerprint="fp",
        device="cpu",
    )


def test_fit_trains_saves_a_checkpoint_and_clears_resume(tmp_path, capsys):
    args = fit_args(tmp_path, train_cfg(max_steps=2))
    outcome = loop.fit(**args)

    assert args["checkpoint_path"].exists()
    assert not args["resume_path"].exists()
    meta = checkpoint_metadata(args["checkpoint_path"])
    assert meta["llm.step"] == "2"
    assert outcome.step == 2
    assert math.isfinite(outcome.val_loss)
    assert outcome.params > 0 and outcome.elapsed >= 0
    assert "done" in capsys.readouterr().out


def test_interrupted_run_resumes_automatically(tmp_path, monkeypatch, capsys):
    cfg = train_cfg(max_steps=3, eval_interval=1, checkpoint_interval=1)
    args = fit_args(tmp_path, cfg)
    original = engine.train_step
    calls = {"n": 0}

    def interrupting(*a, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        return original(*a, **kwargs)

    monkeypatch.setattr(engine, "train_step", interrupting)
    try:
        loop.fit(**args)
    except KeyboardInterrupt:
        pass
    else:
        raise AssertionError("expected the interrupt to propagate")

    assert args["checkpoint_path"].exists()
    assert args["resume_path"].exists()
    info = resume.info(args["resume_path"])
    assert info is not None and info.step == 1 and info.fingerprint == "fp"

    monkeypatch.setattr(engine, "train_step", original)
    capsys.readouterr()
    loop.fit(**args)

    out = capsys.readouterr().out
    assert "resumed at step 1" in out
    assert not args["resume_path"].exists()


def test_changed_settings_are_named_before_starting_fresh(
    tmp_path, monkeypatch, capsys
):
    cfg = train_cfg(max_steps=2, eval_interval=1, checkpoint_interval=1)
    args = fit_args(tmp_path, cfg)
    original = engine.train_step

    calls = 0

    def interrupt(*a, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt
        return original(*a, **kwargs)

    monkeypatch.setattr(engine, "train_step", interrupt)
    try:
        loop.fit(**args)
    except KeyboardInterrupt:
        pass
    else:
        raise AssertionError("expected the interrupt to propagate")

    monkeypatch.setattr(engine, "train_step", original)
    changed = train_cfg(max_steps=3, eval_interval=1, checkpoint_interval=1)
    new_args = fit_args(tmp_path, changed)
    new_args["fingerprint"] = "other"
    capsys.readouterr()

    state_before = args["resume_path"].read_bytes()
    with pytest.raises(CheckpointError, match="max_steps 2 -> 3"):
        loop.fit(**new_args)
    assert args["resume_path"].read_bytes() == state_before


def test_memory_stop_does_not_save_partial_update(tmp_path, monkeypatch):
    args = fit_args(tmp_path, train_cfg(max_steps=2))
    monkeypatch.setattr(
        engine,
        "attempt",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("not enough memory")),
    )
    monkeypatch.setattr(resources, "machine_is_full", lambda: True)
    monkeypatch.setattr(resources, "RAM_WAIT_TRIES", 0)

    try:
        loop.fit(**args)
    except OutOfMemoryError as error:
        assert "out of memory" in str(error).lower()
    else:
        raise AssertionError("expected OutOfMemoryError")

    assert not args["checkpoint_path"].exists()
    assert not args["resume_path"].exists()


@pytest.mark.parametrize(
    ("effective", "micro", "expected"),
    [(2, 2, 1), (24, 3, 1), (30, 5, 2)],
)
def test_train_step_shrinks_micro_batch_on_out_of_memory(
    monkeypatch, effective, micro, expected
):
    cfg = train_cfg(
        max_steps=2, eval_interval=5, effective_batch=effective, batch_size=micro
    )
    model = GPT(MODEL_CFG, ternary_group=cfg.ternary_group)
    optimizer = make_optimizer(model, cfg.lr, cfg.weight_decay)
    plan = plan_for(cfg)
    data = token_data()
    original = engine.attempt
    seen = []
    rng = np.random.default_rng(0)

    def flaky(model, optimizer, data, model_cfg, cfg, plan, device, starts):
        seen.append((plan.batch_size, plan.grad_accum, starts.copy()))
        if len(seen) == 1:
            raise RuntimeError("not enough memory")
        return original(model, optimizer, data, model_cfg, cfg, plan, device, starts)

    monkeypatch.setattr(engine, "attempt", flaky)
    monkeypatch.setattr(resources, "machine_is_full", lambda: False)
    quantize.set_qat(True)
    loss_value, changed = engine.train_step(
        model, optimizer, data, MODEL_CFG, cfg, plan, "cpu", rng
    )
    next_loss, unchanged = engine.train_step(
        model, optimizer, data, MODEL_CFG, cfg, changed, "cpu", rng
    )

    assert [(batch, accum) for batch, accum, _ in seen] == [
        (micro, effective // micro),
        (expected, effective // expected),
        (expected, effective // expected),
    ]
    assert [len(starts) for _, _, starts in seen] == [effective] * 3
    np.testing.assert_array_equal(seen[0][2], seen[1][2])
    assert changed == unchanged
    assert math.isfinite(loss_value) and math.isfinite(next_loss)


def test_chunked_loss_matches_the_whole_batch_loss():
    model = GPT(MODEL_CFG, ternary_group=16)
    quantize.set_qat(True)
    x = torch.randint(0, 16, (2, 8))
    y = torch.randint(0, 16, (2, 8))
    cfg = train_cfg(ce_chunk=7)
    plan = plan_for(cfg)

    chunked = loss.loss_for(model, x, y, cfg, plan)
    chunked.backward()
    gradients = [p.grad.clone() for p in model.parameters()]
    model.zero_grad()
    whole = loss.loss_for(model, x, y, replace(cfg, ce_chunk=0), plan)

    whole.backward()
    for p, g in zip(model.parameters(), gradients, strict=True):
        torch.testing.assert_close(p.grad, g, atol=1e-5, rtol=1e-4)
    assert torch.allclose(chunked, whole, atol=1e-5)


def test_resume_preserves_master_weights_and_final_result(tmp_path, monkeypatch):
    from safetensors.torch import load_file

    cfg = train_cfg(max_steps=3, eval_interval=1, checkpoint_interval=1)
    reference = fit_args(tmp_path / "continuous", cfg)
    interrupted = fit_args(tmp_path / "interrupted", cfg)
    loop.fit(**reference)
    original = engine.train_step
    calls = 0

    def stop_after_one_update(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt
        return original(*args, **kwargs)

    monkeypatch.setattr(engine, "train_step", stop_after_one_update)
    with pytest.raises(KeyboardInterrupt):
        loop.fit(**interrupted)
    monkeypatch.setattr(engine, "train_step", original)
    loop.fit(**interrupted)

    expected = load_file(reference["checkpoint_path"])
    actual = load_file(interrupted["checkpoint_path"])
    assert actual.keys() == expected.keys()
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)
