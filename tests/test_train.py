import json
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
    quantize.set_qat(model, True)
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
    quantize.set_qat(model, True)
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


def test_best_checkpoint_and_reported_test_loss_use_same_model(tmp_path, monkeypatch):
    from tritkit.training.checkpoint import load

    cfg = train_cfg(max_steps=2, eval_interval=1)
    args = fit_args(tmp_path, cfg)
    values = iter([5.0, 1.0, 2.0])
    original = engine.evaluate
    test_data = token_data(2)
    tested = {}
    validated = {}

    def evaluate(model, data, *a, **kwargs):
        if data is test_data:
            tested.update(
                (name, p.detach().clone()) for name, p in model.named_parameters()
            )
            return original(model, data, *a, **kwargs)
        try:
            return next(values)
        except StopIteration:
            validated.update(
                (name, p.detach().clone()) for name, p in model.named_parameters()
            )
            return original(model, data, *a, **kwargs)

    monkeypatch.setattr(engine, "evaluate", evaluate)
    outcome = loop.fit(**args, test_data=test_data)
    meta = checkpoint_metadata(args["checkpoint_path"])
    assert outcome.step == outcome.completed_step == 2
    assert outcome.best_step == int(meta["llm.step"]) == 1
    assert outcome.best_val_loss == float(meta["llm.val_loss"]) == 1.0
    assert outcome.final_val_loss == 2.0
    restored = load(args["checkpoint_path"]).model
    expected = original(
        restored,
        args["val_data"],
        MODEL_CFG,
        cfg,
        args["plan"],
        "cpu",
        np.random.default_rng(cfg.seed + 1),
    )
    assert outcome.val_loss == outcome.exported_val_loss == expected
    metrics = [
        json.loads(line)
        for line in (tmp_path / "metrics.jsonl").read_text().splitlines()
    ]
    assert metrics[-1]["event"] == "test"
    assert metrics[-1]["step"] == 2 and metrics[-1]["checkpoint_step"] == 1
    assert metrics[-1]["processed_tokens"] == 32
    assert metrics[-1]["val_loss"] == outcome.val_loss
    assert metrics[-1]["test_loss"] == outcome.test_loss
    for name, p in restored.named_parameters():
        torch.testing.assert_close(tested[name], p, atol=0, rtol=0)
        torch.testing.assert_close(validated[name], p, atol=0, rtol=0)


def test_interrupt_before_next_update_records_only_completed_steps(
    tmp_path, monkeypatch
):
    cfg = train_cfg(max_steps=3, eval_interval=1, checkpoint_interval=5)
    args = fit_args(tmp_path, cfg)
    original = engine.maybe_throttle

    def interrupt(plan, step, *a, **kwargs):
        if step == 2:
            raise KeyboardInterrupt
        return original(plan, step, *a, **kwargs)

    monkeypatch.setattr(engine, "maybe_throttle", interrupt)
    with pytest.raises(KeyboardInterrupt):
        loop.fit(**args)
    assert resume.info(args["resume_path"]).step == 1
    assert checkpoint_metadata(args["checkpoint_path"])["llm.step"] == "1"
    monkeypatch.setattr(engine, "maybe_throttle", original)
    outcome = loop.fit(**args)
    assert outcome.completed_step == 3


def test_resume_does_not_promote_unevaluated_checkpoint(tmp_path, monkeypatch):
    cfg = train_cfg(max_steps=3, eval_interval=5, checkpoint_interval=1)
    args = fit_args(tmp_path, cfg)
    original_throttle = engine.maybe_throttle
    original_evaluate = engine.evaluate
    validation_calls = 0

    def interrupt(plan, step, *a, **kwargs):
        if step == 2:
            raise KeyboardInterrupt
        return original_throttle(plan, step, *a, **kwargs)

    def evaluate(*a, **kwargs):
        nonlocal validation_calls
        validation_calls += 1
        if validation_calls == 1:
            return 0.1  # Untrained baseline must never be selected as best.
        if validation_calls == 2:
            return 2.0  # Only the final completed update was evaluated.
        return original_evaluate(*a, **kwargs)

    monkeypatch.setattr(engine, "maybe_throttle", interrupt)
    monkeypatch.setattr(engine, "evaluate", evaluate)
    with pytest.raises(KeyboardInterrupt):
        loop.fit(**args)
    assert checkpoint_metadata(args["checkpoint_path"])["llm.step"] == "1"
    assert math.isnan(
        float(checkpoint_metadata(args["checkpoint_path"])["llm.val_loss"])
    )
    assert not args["best_path"].exists()
    monkeypatch.setattr(engine, "maybe_throttle", original_throttle)
    outcome = loop.fit(**args)
    assert outcome.completed_step == outcome.best_step == 3
    assert outcome.best_val_loss == 2.0


@pytest.mark.parametrize("crash_stage", ["before_pointer", "publishing_alias"])
def test_crash_between_checkpoint_and_resume_recovers_matching_generation(
    tmp_path, monkeypatch, crash_stage, capsys
):
    from safetensors.torch import load_file

    from tritkit.training import artifacts

    cfg = train_cfg(max_steps=3, eval_interval=1, checkpoint_interval=1)
    reference = fit_args(tmp_path / "continuous", cfg)
    interrupted = fit_args(tmp_path / "interrupted", cfg)
    loop.fit(**reference)
    if crash_stage == "before_pointer":
        saved = artifacts.save_resume

        def fail_before_pointer(*args, **kwargs):
            if args[4] == 2:  # step
                raise OSError("simulated failure staging optimizer state")
            return saved(*args, **kwargs)

        with monkeypatch.context() as m:
            m.setattr(artifacts, "save_resume", fail_before_pointer)
            with pytest.raises(OSError, match="staging optimizer state"):
                loop.fit(**interrupted)
        recovered_step = 1
        assert checkpoint_metadata(interrupted["checkpoint_path"])["llm.step"] == "1"
        assert resume.info(interrupted["resume_path"]).step == 1
    else:
        saved = artifacts._publish_alias
        calls = 0

        def fail_alias(source, target):
            nonlocal calls
            if target == interrupted["resume_path"]:
                calls += 1
                if calls == 2:
                    raise OSError("simulated failure publishing optimizer state")
            return saved(source, target)

        with monkeypatch.context() as m:
            m.setattr(artifacts, "_publish_alias", fail_alias)
            with pytest.raises(OSError, match="publishing optimizer state"):
                loop.fit(**interrupted)
        recovered_step = 2
        # Public filenames are inconsistent, but the committed generation is
        # intact and must win over the mismatched pair.
        assert checkpoint_metadata(interrupted["checkpoint_path"])["llm.step"] == "2"
        assert resume.info(interrupted["resume_path"]).step == 1

    capsys.readouterr()
    loop.fit(**interrupted)
    assert f"resumed at step {recovered_step}" in capsys.readouterr().out
    assert not artifacts.has_pair(interrupted["resume_path"])
    expected = load_file(reference["checkpoint_path"])
    actual = load_file(interrupted["checkpoint_path"])
    assert expected.keys() == actual.keys()
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)


def test_test_evaluation_exhaustion_preserves_completed_training(tmp_path, monkeypatch):
    from tritkit.training import artifacts

    cfg = train_cfg(max_steps=2, eval_interval=1)
    args = fit_args(tmp_path, cfg)
    test_data = token_data(2)
    original = engine.evaluate

    def fail(model, data, *a, **kwargs):
        if data is test_data:
            raise engine.MemoryExhausted("simulated evaluation OOM")
        return original(model, data, *a, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(engine, "evaluate", fail)
        with pytest.raises(OutOfMemoryError, match="completed training state"):
            loop.fit(**args, test_data=test_data)
    assert artifacts.has_pair(args["resume_path"])
    assert resume.info(args["resume_path"]).step == 2

    def no_training(*a, **k):
        pytest.fail("A completed update should not be repeated")

    monkeypatch.setattr(engine, "train_step", no_training)
    outcome = loop.fit(**args, test_data=test_data)
    assert outcome.completed_step == 2 and outcome.test_loss is not None
    assert not artifacts.has_pair(args["resume_path"])


def test_adaptive_training_resume_keeps_reduced_lr_and_stops_at_plateau(
    tmp_path, monkeypatch
):
    from tritkit import QualityConfig
    from tritkit.utils import lr_at

    q = QualityConfig(
        min_steps=1,
        min_eval_windows=2,
        patience=1,
        min_delta=0.01,
        max_lr_reductions=1,
        lr_factor=0.5,
    )
    cfg = train_cfg(max_steps=8, eval_interval=1, checkpoint_interval=99, quality=q)
    args = fit_args(tmp_path, cfg)
    original_throttle = engine.maybe_throttle
    test_data = token_data(2)
    losses = []

    def constant_validation(model, data, *a, **kwargs):
        # The test set is deliberately different. It must not influence decisions.
        if data is test_data:
            return 0.25
        losses.append(1.0)
        return 1.0

    def interrupt(plan, step, *a, **kwargs):
        if step == 3:
            raise KeyboardInterrupt
        return original_throttle(plan, step, *a, **kwargs)

    monkeypatch.setattr(engine, "evaluate", constant_validation)
    monkeypatch.setattr(engine, "maybe_throttle", interrupt)
    with pytest.raises(KeyboardInterrupt):
        loop.fit(**args, test_data=test_data)
    assert resume.info(args["resume_path"]).step == 2
    monkeypatch.setattr(engine, "maybe_throttle", original_throttle)
    outcome = loop.fit(**args, test_data=test_data)
    assert outcome.step == 3 and outcome.best_step == 1
    assert outcome.stop_reason == "validation_plateau"
    assert [d["action"] for d in outcome.quality["decisions"]] == [
        "reduce_lr",
        "early_stop",
    ]
    assert outcome.test_loss == 0.25
    entries = [
        json.loads(line)
        for line in (tmp_path / "metrics.jsonl").read_text().splitlines()
    ]
    updates = [r for r in entries if r["event"] == "train"]
    assert [r["step"] for r in updates] == [1, 2, 3]
    assert updates[-1]["learning_rate"] == pytest.approx(
        lr_at(3, cfg.lr, cfg.warmup_steps, cfg.max_steps, cfg.min_lr_ratio) * 0.5
    )
    assert (
        entries[-1]["processed_tokens"]
        == 3 * cfg.effective_batch * MODEL_CFG.block_size
    )


def test_early_stopped_run_resumes_final_evaluation_without_more_updates(
    tmp_path, monkeypatch
):
    from tritkit import QualityConfig

    cfg = train_cfg(
        max_steps=8,
        eval_interval=1,
        checkpoint_interval=99,
        quality=QualityConfig(
            min_steps=1, min_eval_windows=2, patience=1, max_lr_reductions=0
        ),
    )
    args = fit_args(tmp_path, cfg)
    test_data = token_data(2)
    original_train = engine.train_step
    updates = []
    failed = False

    def track(*a, **kwargs):
        result = original_train(*a, **kwargs)
        updates.append(1)
        return result

    def evaluate(model, data, *a, **kwargs):
        nonlocal failed
        if data is test_data and not failed:
            failed = True
            raise engine.MemoryExhausted("test evaluation interrupted")
        return 2.0

    monkeypatch.setattr(engine, "train_step", track)
    monkeypatch.setattr(engine, "evaluate", evaluate)
    with pytest.raises(
        OutOfMemoryError, match="completed training state was preserved"
    ):
        loop.fit(**args, test_data=test_data)
    assert resume.info(args["resume_path"]).step == 2
    assert len(updates) == 2
    outcome = loop.fit(**args, test_data=test_data)
    assert outcome.completed_step == 2 and outcome.stop_reason == "validation_plateau"
    assert len(updates) == 2
