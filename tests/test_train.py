import math
from dataclasses import replace

import numpy as np
import torch

from tritkit.config import ModelConfig, TrainConfig
from tritkit.data.tokenizer import BPETokenizer
from tritkit.errors import OutOfMemoryError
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
    assert info is not None and info.step == 2 and info.fingerprint == "fp"

    monkeypatch.setattr(engine, "train_step", original)
    capsys.readouterr()
    loop.fit(**args)

    out = capsys.readouterr().out
    assert "resumed at step 2" in out
    assert "resume=False starts over" in out
    assert not args["resume_path"].exists()


def test_changed_settings_are_named_before_starting_fresh(
    tmp_path, monkeypatch, capsys
):
    cfg = train_cfg(max_steps=2, eval_interval=1, checkpoint_interval=1)
    args = fit_args(tmp_path, cfg)
    original = engine.train_step

    def interrupt(*a, **kwargs):
        raise KeyboardInterrupt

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

    outcome = loop.fit(**new_args)
    captured = capsys.readouterr()
    assert "cannot resume" in captured.err
    assert "max_steps 2 -> 3" in captured.err
    assert "learning-rate schedule depends on max_steps" in captured.err
    assert "resumed at step" not in captured.out
    assert outcome.step == 3


def test_memory_stop_saves_state_and_raises_out_of_memory(tmp_path, monkeypatch):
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

    assert args["checkpoint_path"].exists()
    assert args["resume_path"].exists()


def test_train_step_shrinks_micro_batch_on_out_of_memory(tmp_path, monkeypatch):
    cfg = train_cfg(max_steps=1, eval_interval=5)
    model = GPT(MODEL_CFG, ternary_group=cfg.ternary_group)
    optimizer = make_optimizer(model, cfg.lr, cfg.weight_decay)
    plan = plan_for(cfg)
    data = token_data()
    original = engine.attempt
    seen: list[int] = []

    def flaky(model, optimizer, data, model_cfg, cfg, plan, device, starts):
        seen.append(plan.batch_size)
        if plan.batch_size > 1:
            raise RuntimeError("not enough memory")
        return original(model, optimizer, data, model_cfg, cfg, plan, device, starts)

    monkeypatch.setattr(engine, "attempt", flaky)
    monkeypatch.setattr(resources, "machine_is_full", lambda: False)
    quantize.set_qat(True)
    loss_value, changed = engine.train_step(
        model,
        optimizer,
        data,
        MODEL_CFG,
        cfg,
        plan,
        "cpu",
        np.random.default_rng(0),
    )

    assert seen == [2, 1]
    assert (changed.batch_size, changed.grad_accum) == (1, 2)
    assert math.isfinite(loss_value)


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
