"""Hardware probing and the resource policy for a training run.

The goal is not speed, it is a machine that stays usable. Three things freeze
a desktop during training:

1. Thread oversubscription: torch sizes its thread pool to every logical core,
   so the desktop loses the cores it needs to redraw the screen.
2. RAM pressure: once Windows starts swapping to the page file, everything
   stops for seconds at a time.
3. Threads that spin while they wait between kernels, burning a core with
   nothing to do.

This module decides the thread count, the wait behaviour, the device and the
micro batch. It does not import torch at module level: the thread policy has
to be applied *before* torch is imported, while the GPU can only be probed
*after*. Hence the two-phase probe.
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, replace

try:  # optional: fall back to conservative guesses without it
    import psutil
except ImportError:  # pragma: no cover - psutil is a declared dependency
    psutil = None

# --- policy constants ------------------------------------------------------

MAX_CPU_FRACTION = 0.75
RAM_HEADROOM_GB = 2.0
RAM_MARGIN = 1.5
RAM_MIN_FREE_GB = 0.25
RAM_FLOOR_GB = 0.10
RAM_WAIT_SECONDS = 30
RAM_WAIT_TRIES = 10
VRAM_HEADROOM_GB = 1.5
EFFECTIVE_BATCH = 32

# Between parallel regions a waiting thread either spins or sleeps. Spinning
# keeps a core busy with nothing to do; sleeping gives it back without
# touching the core count. KMP_BLOCKTIME is how long MKL keeps polling, in ms.
WAIT_ENV = {"OMP_WAIT_POLICY": "passive", "KMP_BLOCKTIME": "1"}


# --- probe -----------------------------------------------------------------


@dataclass(frozen=True)
class CpuProbe:
    physical: int
    logical: int
    ram_total_gb: float
    ram_avail_gb: float


@dataclass(frozen=True)
class GpuProbe:
    available: bool
    name: str | None = None
    total_gb: float | None = None
    free_gb: float | None = None
    bf16: bool = False


def probe_cpu() -> CpuProbe:
    """Read CPU and RAM shape. Uses psutil only, so it is safe before torch."""
    logical = os.cpu_count() or 1
    physical = logical
    ram_total = ram_avail = 4.0

    if psutil is not None:
        physical = psutil.cpu_count(logical=False) or logical
        vm = psutil.virtual_memory()
        ram_total = vm.total / 1e9
        ram_avail = vm.available / 1e9

    return CpuProbe(
        physical=max(1, physical),
        logical=max(1, logical),
        ram_total_gb=ram_total,
        ram_avail_gb=ram_avail,
    )


def probe_gpu() -> GpuProbe:
    """Read GPU shape. Imports torch, so call only after `apply_env`."""
    try:
        import torch
    except Exception:
        return GpuProbe(available=False)

    try:
        if not torch.cuda.is_available():
            return GpuProbe(available=False)
        free, total = torch.cuda.mem_get_info()
        name = torch.cuda.get_device_name(0)
    except Exception as error:
        warnings.warn(
            f"CUDA probe failed. Using CPU: {error}", RuntimeWarning, stacklevel=2
        )
        return GpuProbe(available=False)

    try:
        bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    except Exception as error:
        warnings.warn(
            f"Could not check BF16 support on {name}. Using CUDA FP32: {error}",
            RuntimeWarning,
            stacklevel=2,
        )
        bf16 = False

    return GpuProbe(
        available=True,
        name=name,
        bf16=bf16,
        total_gb=total / 1e9,
        free_gb=free / 1e9,
    )


# --- plan ------------------------------------------------------------------


@dataclass(frozen=True)
class Plan:
    threads: int
    device: str
    batch_size: int
    grad_accum: int
    dtype: str
    priority: str

    @property
    def use_cuda(self) -> bool:
        return self.device == "cuda"


def _policy_threads(cpu: CpuProbe) -> int:
    """Threads for CPU-bound work: physical minus one, capped at 75% logical."""
    by_core = max(1, cpu.physical - 1)
    by_cap = max(1, int(cpu.logical * MAX_CPU_FRACTION))
    return min(by_core, by_cap)


def choose_threads(cpu: CpuProbe) -> int:
    """Just the number, for callers that do not need the explanation."""
    return _policy_threads(cpu)


def _choose_device(gpu: GpuProbe | None) -> tuple[str, str]:
    if gpu is None or not gpu.available:
        return "cpu", "fp32"
    if gpu.free_gb is not None and gpu.free_gb < VRAM_HEADROOM_GB:
        return "cpu", "fp32"
    return "cuda", "bf16" if gpu.bf16 else "fp32"


def plan_for(
    cpu: CpuProbe,
    gpu: GpuProbe | None = None,
    *,
    effective_batch: int = EFFECTIVE_BATCH,
    batch_size: int | None = None,
) -> Plan:
    """Pick resources for a training run.

    `effective_batch` and `batch_size` come from `TrainConfig`. The micro
    batch is clamped to the effective batch, so the accumulation count is
    always at least one and the product is preserved.
    """
    threads = _policy_threads(cpu)
    device, dtype = _choose_device(gpu)
    micro = max(1, min(batch_size or effective_batch, effective_batch))
    accum = max(1, effective_batch // micro)
    return Plan(
        threads=threads,
        device=device,
        batch_size=micro,
        grad_accum=accum,
        dtype=dtype,
        priority="below_normal",
    )


# --- apply -----------------------------------------------------------------


def apply_env(plan: Plan) -> None:
    """Size the BLAS pools before torch is imported, and stop them spinning.

    Assigned rather than defaulted: a stale OMP_NUM_THREADS in the shell would
    otherwise silently win and the printed plan would be a lie.
    """
    value = str(plan.threads)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = value
    for name, wait in WAIT_ENV.items():
        os.environ[name] = wait


def apply_torch(plan: Plan) -> None:
    """Apply the parts that only exist once torch is loaded."""
    try:
        import torch
    except ImportError:
        return

    torch.set_num_threads(plan.threads)
    try:
        # Must run before the first parallel region; harmless if too late.
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    _set_priority(plan.priority)


def _set_priority(priority: str) -> None:
    """Lower our scheduling priority so the desktop keeps responding."""
    if priority != "below_normal" or psutil is None or os.name != "nt":
        return
    try:
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass


def available_ram_gb() -> float | None:
    """Free RAM in GB, or None when psutil is missing."""
    if psutil is None:
        return None
    try:
        return psutil.virtual_memory().available / 1e9
    except Exception:  # pragma: no cover - psutil is a declared dependency
        return None


def process_rss_gb() -> float | None:
    """Resident memory of this process, in GB."""
    if psutil is None:
        return None
    try:
        return psutil.Process().memory_info().rss / 1e9
    except Exception:  # pragma: no cover
        return None


def machine_is_full() -> bool:
    """True when the machine has no memory left for anything at all.

    A step that is merely too big for the free memory is fixed by shrinking
    it; a machine with nothing left is fixed by waiting for whatever took the
    memory to give it back.
    """
    free = available_ram_gb()
    return free is not None and free < RAM_FLOOR_GB


def need_free_gb(peak_gb: float | None) -> float:
    """How much free memory the guard insists on.

    Before the first step there is no measurement, so the fixed headroom
    stands in. Afterwards the answer is scaled to what this run has actually
    used, which is the only number that knows how big the model is.
    """
    if peak_gb is None:
        return RAM_HEADROOM_GB
    return max(RAM_MIN_FREE_GB, peak_gb * RAM_MARGIN)


def shrink_micro_batch(plan: Plan) -> Plan | None:
    """Reduce the micro batch to at most half while preserving its product."""
    if plan.batch_size <= 1:
        return None

    effective_batch = plan.batch_size * plan.grad_accum
    micro = plan.batch_size // 2
    # The new micro batch must divide the original effective batch exactly.
    # One always divides it, even when the previous micro batch was odd.
    while effective_batch % micro:
        micro -= 1
    return replace(plan, batch_size=micro, grad_accum=effective_batch // micro)


def throttle_if_low_ram(plan: Plan, peak_gb: float | None = None) -> Plan | None:
    """Shrink the micro batch when RAM gets close to the page file.

    The product batch_size * grad_accum is preserved, so the optimiser still
    sees the same effective batch. Returns the adjusted plan, or None when
    there is nothing to change.
    """
    if plan.batch_size <= 1:
        return None
    if machine_is_full():
        # Nothing is left for anything. A smaller step would not fit either,
        # so leave the size alone and let the retry path wait for the memory.
        return None

    available = available_ram_gb()
    if available is None or available >= need_free_gb(peak_gb):
        return None

    return shrink_micro_batch(plan)
