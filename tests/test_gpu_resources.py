from dataclasses import replace

import pytest
import torch

from tritkit import TrainConfig
from tritkit.presets import PRESETS
from tritkit.training import resources
from tritkit.training.resources import CpuProbe, GpuProbe

CPU = CpuProbe(physical=6, logical=12, ram_total_gb=16.0, ram_avail_gb=8.0)


def test_t4_fp16_probe_and_uses_current_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)

    def mem_info(index):
        assert index == 1
        return 15_530_000_000, 15_640_000_000

    def name(index):
        assert index == 1
        return "Tesla T4"

    def capability(index):
        assert index == 1
        return 7, 5

    monkeypatch.setattr(torch.cuda, "mem_get_info", mem_info)
    monkeypatch.setattr(torch.cuda, "get_device_name", name)
    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
    monkeypatch.setattr(
        torch.cuda, "is_bf16_supported", lambda including_emulation: False
    )
    gpu = resources.probe_gpu()
    plan = resources.plan_for(CPU, gpu)
    assert gpu.fp16 and not gpu.bf16
    assert (plan.device, plan.dtype) == ("cuda", "fp16")


def test_bf16_preferred_to_fp16():
    gpu = GpuProbe(available=True, free_gb=8, total_gb=10, bf16=True, fp16=True)
    assert resources.plan_for(CPU, gpu).dtype == "bf16"


def test_gpu_vram_estimate_accounts_for_model_qat_and_activation():
    model = PRESETS["nano"]
    train = TrainConfig()
    base = resources.estimate_vram_bytes(model, train, 1, "fp16")
    assert resources.estimate_vram_bytes(model, train, 2, "fp16") > base
    assert resources.estimate_vram_bytes(model, train, 1, "fp32") > base
    assert resources.estimate_vram_bytes(PRESETS["large"], train, 1, "fp16") > base
    longer = replace(model, block_size=model.block_size * 2)
    assert resources.estimate_vram_bytes(longer, train, 1, "fp16") > base


def test_gpu_vram_dynamic_microbatch_preserves_product():
    model = PRESETS["tiny"]
    train = TrainConfig(effective_batch=30, batch_size=30)
    # Construct a GPU budget large enough for microbatch 5 but no divisor above 5.
    req = resources.estimate_vram_bytes(model, train, 5, "fp16") / 1e9
    gpu = GpuProbe(
        available=True,
        free_gb=req + resources.VRAM_HEADROOM_GB + 0.00001,
        fp16=True,
    )
    plan = resources.plan_for(
        CPU, gpu, effective_batch=30, batch_size=30, model_cfg=model, train_cfg=train
    )
    assert (plan.device, plan.dtype, plan.batch_size, plan.grad_accum) == (
        "cuda",
        "fp16",
        5,
        6,
    )
    assert plan.diagnostic and "not a guarantee" in plan.diagnostic


def test_static_optimizer_memory_prevents_undersized_cuda_selection():
    gpu = GpuProbe(available=True, total_gb=15.64, free_gb=15.53, fp16=True)
    plan = resources.plan_for(
        CPU,
        gpu,
        batch_size=1,
        model_cfg=PRESETS["xxl"],
        train_cfg=TrainConfig(),
        gpu_batch_size=32,
    )
    assert plan.device == "cpu"
    assert (plan.batch_size, plan.grad_accum) == (1, 32)
    assert plan.diagnostic and "CUDA skipped" in plan.diagnostic


def test_unknown_free_vram_falls_back_to_cpu():
    assert resources.plan_for(CPU, GpuProbe(available=True)).device == "cpu"


@pytest.mark.parametrize("free,expected", [(0.01, 4), (0.9, None)])
def test_runtime_cuda_throttle(monkeypatch, free, expected):
    plan = resources.plan_for(
        CPU, GpuProbe(available=True, free_gb=10, fp16=True), batch_size=8
    )
    monkeypatch.setattr(resources, "available_vram_gb", lambda: free)
    adjusted = resources.throttle_if_low_vram(plan)
    if expected is None:
        assert adjusted is None
    else:
        assert adjusted.batch_size == expected
        assert adjusted.batch_size * adjusted.grad_accum == 32
