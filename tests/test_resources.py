import os
import types

import pytest

from tritkit.training import resources
from tritkit.training.resources import CpuProbe, GpuProbe

CPU = CpuProbe(physical=6, logical=12, ram_total_gb=16.0, ram_avail_gb=8.0)


class _FakePsutil:
    """Only the one call the RAM guard makes."""

    def __init__(self, available_gb: float) -> None:
        self._available = available_gb * 1e9

    def virtual_memory(self) -> types.SimpleNamespace:
        return types.SimpleNamespace(available=self._available)


def test_micro_batch_and_accumulation_come_from_the_arguments():
    plan = resources.plan_for(CPU, effective_batch=64, batch_size=16)
    assert (plan.batch_size, plan.grad_accum) == (16, 4)


def test_accumulation_is_one_when_micro_matches_effective():
    plan = resources.plan_for(CPU, effective_batch=32, batch_size=32)
    assert plan.grad_accum == 1


def test_micro_batch_never_exceeds_the_effective_batch():
    plan = resources.plan_for(CPU, effective_batch=8, batch_size=32)
    assert (plan.batch_size, plan.grad_accum) == (8, 1)


def test_thread_policy_is_physical_minus_one_capped_at_75_percent():
    assert resources.choose_threads(CPU) == 5
    tight = CpuProbe(physical=8, logical=8, ram_total_gb=16.0, ram_avail_gb=8.0)
    assert resources.choose_threads(tight) == 6


def test_gpu_is_used_only_with_enough_free_vram():
    tiny = GpuProbe(available=True, name="test gpu", total_gb=1.0, free_gb=0.4)
    assert resources.plan_for(CPU, tiny).device == "cpu"

    roomy = GpuProbe(
        available=True, name="test gpu", total_gb=8.0, free_gb=6.0, bf16=True
    )
    plan = resources.plan_for(CPU, roomy)
    assert plan.device == "cuda" and plan.dtype == "bf16"
    t4 = GpuProbe(available=True, free_gb=10.0, bf16=False)
    assert resources.plan_for(CPU, t4).dtype == "fp32"


def test_ram_guard_halves_the_batch_when_memory_runs_low(monkeypatch):
    plan = resources.plan_for(CPU, effective_batch=32, batch_size=32)
    monkeypatch.setattr(resources, "psutil", _FakePsutil(available_gb=0.5))
    adjusted = resources.throttle_if_low_ram(plan)
    assert (adjusted.batch_size, adjusted.grad_accum) == (16, 2)
    assert (
        adjusted.batch_size * adjusted.grad_accum == plan.batch_size * plan.grad_accum
    )


@pytest.mark.parametrize(
    ("effective", "micro", "expected"),
    [(24, 3, 1), (25, 5, 1), (30, 5, 2), (35, 7, 1)],
)
def test_ram_guard_preserves_effective_batch_for_odd_micro_batches(
    monkeypatch, effective, micro, expected
):
    plan = resources.plan_for(CPU, effective_batch=effective, batch_size=micro)
    monkeypatch.setattr(resources, "psutil", _FakePsutil(available_gb=0.5))
    adjusted = resources.throttle_if_low_ram(plan)
    assert adjusted is not None
    assert (adjusted.batch_size, adjusted.grad_accum) == (
        expected,
        effective // expected,
    )
    assert adjusted.batch_size * adjusted.grad_accum == effective


def test_ram_guard_leaves_roomy_machines_alone(monkeypatch):
    plan = resources.plan_for(CPU, effective_batch=32, batch_size=32)
    monkeypatch.setattr(resources, "psutil", _FakePsutil(available_gb=8.0))
    assert resources.throttle_if_low_ram(plan) is None


def test_ram_guard_can_shrink_more_than_once(monkeypatch):
    monkeypatch.setattr(resources, "psutil", _FakePsutil(available_gb=0.5))
    plan = resources.plan_for(CPU, effective_batch=32, batch_size=32)
    first = resources.throttle_if_low_ram(plan)
    second = resources.throttle_if_low_ram(first)
    assert (first.batch_size, second.batch_size) == (16, 8)
    assert second.batch_size * second.grad_accum == 32


def test_the_guard_scales_to_the_measured_footprint(monkeypatch):
    monkeypatch.setattr(resources, "psutil", _FakePsutil(available_gb=1.3))
    plan = resources.plan_for(CPU, effective_batch=32, batch_size=32)
    assert resources.throttle_if_low_ram(plan) is not None
    assert resources.throttle_if_low_ram(plan, peak_gb=0.8) is None


def test_required_free_memory_scales_with_the_measurement():
    assert resources.need_free_gb(None) == resources.RAM_HEADROOM_GB
    assert resources.need_free_gb(0.8) == pytest.approx(1.2)


def test_a_machine_is_full_only_below_the_floor(monkeypatch):
    monkeypatch.setattr(resources, "available_ram_gb", lambda: 0.05)
    assert resources.machine_is_full()
    monkeypatch.setattr(resources, "available_ram_gb", lambda: 0.5)
    assert not resources.machine_is_full()
    monkeypatch.setattr(resources, "available_ram_gb", lambda: None)
    assert not resources.machine_is_full()


def test_ram_guard_stops_at_one_sequence(monkeypatch):
    monkeypatch.setattr(resources, "psutil", _FakePsutil(available_gb=0.5))
    plan = resources.plan_for(CPU, effective_batch=2, batch_size=2)
    smallest = resources.throttle_if_low_ram(plan)
    assert (smallest.batch_size, smallest.grad_accum) == (1, 2)
    assert resources.throttle_if_low_ram(smallest) is None


def test_apply_env_sets_threads_and_wait_policy(monkeypatch):
    monkeypatch.setattr(os, "environ", {})
    plan = resources.plan_for(CPU)
    resources.apply_env(plan)
    assert os.environ["OMP_NUM_THREADS"] == str(plan.threads)
    assert os.environ["OMP_WAIT_POLICY"] == "passive"
    assert os.environ["KMP_BLOCKTIME"] == "1"


def test_bf16_probe_error_keeps_t4_on_cuda(monkeypatch):
    import torch

    def fail_probe(**kwargs):
        raise TypeError("unexpected keyword argument 'including_emulation'")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index: (7, 5))
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda index: (15_530_000_000, 15_640_000_000)
    )
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "Tesla T4")
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", fail_probe)

    with pytest.warns(RuntimeWarning, match="Using CUDA FP16"):
        gpu = resources.probe_gpu()
    plan = resources.plan_for(CPU, gpu)
    assert gpu.free_gb == 15.53
    assert (plan.device, plan.dtype) == ("cuda", "fp16")
