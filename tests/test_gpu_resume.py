import numpy as np
import torch

from tritkit.training import optimize, resume


def test_scaler_state_persists_without_cuda_initialization(tmp_path):
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    state = {
        "scale": 8192.0,
        "growth_factor": 2.0,
        "backoff_factor": 0.5,
        "growth_interval": 2000,
        "_growth_tracker": 15,
        "tritkit_fp16_fallback": True,
    }
    optimize.restore_scaler_state(optimizer, state)
    path = tmp_path / "resume.safetensors"
    resume.save(
        path,
        model,
        optimizer,
        step=1,
        train_rng=np.random.default_rng(1),
        eval_rng=np.random.default_rng(2),
        fingerprint="test",
    )
    fresh = torch.nn.Linear(1, 1)
    fresh_opt = torch.optim.AdamW(fresh.parameters())
    assert resume.load(path, fresh, fresh_opt) is not None
    assert optimize.scaler_state(fresh_opt) == state
    assert optimize.fp16_fallback(fresh_opt)
    assert getattr(fresh_opt, "_tritkit_scaler", None) is None
