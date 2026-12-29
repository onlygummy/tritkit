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

from ..config import ModelConfig, TrainConfig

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
VRAM_RESERVE_FRACTION = 0.10
VRAM_RUNTIME_FLOOR_GB = 0.5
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
    fp16: bool = False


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
        # Match the device behind torch.device("cuda"), not always device 0.
        index = torch.cuda.current_device()
        free, total = torch.cuda.mem_get_info(index)
        name = torch.cuda.get_device_name(index)
    except Exception as error:
        warnings.warn(
            f"CUDA probe failed. Using CPU: {error}", RuntimeWarning, stacklevel=2
        )
        return GpuProbe(available=False)

    # CUDA FP16 is natively supported on compute capability 5.3 and later.
    # A probe failure is not proof of support, so retain FP32 in that case.
    try:
        fp16 = torch.cuda.get_device_capability(index) >= (5, 3)
    except Exception:
        fp16 = False

    try:
        bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    except Exception as error:
        fallback = "FP16" if fp16 else "FP32"
        warnings.warn(
            f"Could not check BF16 support on {name}. Using CUDA {fallback}: {error}",
            RuntimeWarning,
            stacklevel=2,
        )
        bf16 = False

    return GpuProbe(
        available=True,
        name=name,
        bf16=bf16,
        fp16=fp16,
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
    diagnostic: str | None = None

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
    if gpu.free_gb is None or gpu.free_gb < VRAM_HEADROOM_GB:
        return "cpu", "fp32"
    dtype = "bf16" if gpu.bf16 else "fp16" if gpu.fp16 else "fp32"
    return "cuda", dtype


def estimate_vram_bytes(
    model_cfg: ModelConfig, train_cfg: TrainConfig, micro: int, dtype: str
) -> int:
    """Rough peak budget, not an allocator/kernel-specific guarantee.

    Keep fp32 master weights, gradients and AdamW moments in the estimate;
    QAT caches and STE copies are also dense during training. Conservatively
    budget unfused attention intermediates and the FP32 chunked loss, even
    when a CUDA kernel may in practice use less memory.
    """
    from ..presets import estimate

    est = estimate(model_cfg, train=train_cfg)
    d, t, n, h, v = (
        model_cfg.d_model,
        model_cfg.block_size,
        model_cfg.n_layers,
        model_cfg.n_heads,
        model_cfg.vocab_size,
    )
    compute_bytes = 4 if dtype == "fp32" else 2
    # AdamW may use foreach temporaries (one parameter-sized set).
    static = est.training_base_bytes + 4 * est.parameters
    # Cached fake weights and STE/autocast copies remain dense, not packed.
    qat = 12 * est.ternary_parameters
    activations = micro * n * (24 * t * d + 2 * h * t * t) * compute_bytes
    # RoPE buffers are stored in FP32.
    rotary = 4 * n * t * (d // h)
    rows = micro * t
    if train_cfg.ce_chunk:
        rows = min(rows, train_cfg.ce_chunk)
    # Loss and its custom backward may construct FP32 logits/probabilities.
    logits = rows * v * 4 * 3
    return static + qat + activations + rotary + logits


def _divisor_at_most(effective: int, micro: int) -> int:
    """Largest divisor of effective no greater than micro (at least one)."""
    micro = max(1, min(micro, effective))
    while effective % micro:
        micro -= 1
    return micro


def plan_for(
    cpu: CpuProbe,
    gpu: GpuProbe | None = None,
    *,
    effective_batch: int = EFFECTIVE_BATCH,
    batch_size: int | None = None,
    model_cfg: ModelConfig | None = None,
    train_cfg: TrainConfig | None = None,
    gpu_batch_size: int | None = None,
) -> Plan:
    """Pick a feasible starting resource plan and preserve the effective batch.

    On CUDA, where model/train settings are available, fit a microbatch
    against a conservative memory estimate and measured free VRAM. A CUDA
    estimate is not a guarantee: kernels, allocator fragmentation, and
    other processes can change actual peak memory. Runtime OOM retries remain
    necessary. The CPU batch cap applies on a CPU fallback.
    """
    threads = _policy_threads(cpu)
    device, dtype = _choose_device(gpu)
    micro = _divisor_at_most(effective_batch, batch_size or effective_batch)
    diagnostic = None
    if device == "cuda" and gpu is not None and model_cfg is not None:
        train = train_cfg or TrainConfig()
        # Leave space for the CUDA runtime, allocator, and other processes.
        free = gpu.free_gb
        assert free is not None
        reserve = max(VRAM_HEADROOM_GB, (gpu.total_gb or free) * VRAM_RESERVE_FRACTION)
        budget = max(0, free - reserve) * 1e9
        candidate = _divisor_at_most(effective_batch, gpu_batch_size or micro)
        required = estimate_vram_bytes(model_cfg, train, candidate, dtype)
        while required > budget and candidate > 1:
            candidate = _divisor_at_most(effective_batch, candidate - 1)
            required = estimate_vram_bytes(model_cfg, train, candidate, dtype)
        if required <= budget:
            micro = candidate
            diagnostic = (
                f"VRAM estimate {required / 1e9:.2f} GB for microbatch {micro}, "
                f"{free:.2f} GB free ({reserve:.2f} GB reserved); not a guarantee"
            )
        else:
            device, dtype = "cpu", "fp32"
            diagnostic = (
                f"CUDA skipped: estimated minimum {required / 1e9:.2f} GB "
                f"exceeds {budget / 1e9:.2f} GB VRAM budget"
            )
    elif device == "cpu" and gpu is not None and gpu.available:
        diagnostic = "CUDA skipped: inadequate or unknown free VRAM"

    return Plan(
        threads=threads,
        device=device,
        batch_size=micro,
        grad_accum=effective_batch // micro,
        dtype=dtype,
        priority="below_normal",
        diagnostic=diagnostic,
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


def available_vram_gb() -> float | None:
    """Free VRAM plus cached allocator space that this process can reuse."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        free, _ = torch.cuda.mem_get_info()
        reusable = max(0, torch.cuda.memory_reserved() - torch.cuda.memory_allocated())
        return (free + reusable) / 1e9
    except Exception:
        return None


def throttle_if_low_vram(plan: Plan) -> Plan | None:
    if not plan.use_cuda or plan.batch_size <= 1:
        return None
    available = available_vram_gb()
    if available is None or available >= VRAM_RUNTIME_FLOOR_GB:
        return None
    return shrink_micro_batch(plan)
