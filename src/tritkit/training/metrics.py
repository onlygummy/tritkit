"""Small JSON Lines training journal with a recoverable resume boundary.

The console remains human readable; the journal writes one structured record
at a time without retaining a history in RAM. Data written after the last
committed optimizer checkpoint can be lost when a process is killed. On
resume, discard those uncommitted records before appending new observations.
"""

from __future__ import annotations

import json
import math
import os
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path

from . import resources
from .resources import Plan


def _finite(value: float | None) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return float(value)


def _perplexity(loss: float | None) -> float | None:
    if loss is None:
        return None
    try:
        return _finite(math.exp(loss))
    except OverflowError:
        return None


def _vram(device: str) -> dict[str, int | None]:
    fields = {
        "vram_allocated_bytes": None,
        "vram_reserved_bytes": None,
        "vram_peak_allocated_bytes": None,
        "vram_peak_reserved_bytes": None,
        "vram_free_bytes": None,
        "vram_total_bytes": None,
    }
    if not device.startswith("cuda"):
        return fields
    try:
        import torch

        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info(device)
            fields.update(
                vram_allocated_bytes=torch.cuda.memory_allocated(device),
                vram_reserved_bytes=torch.cuda.memory_reserved(device),
                vram_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                vram_peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                vram_free_bytes=free,
                vram_total_bytes=total,
            )
    except (ImportError, OSError, RuntimeError):
        # Metrics are diagnostic; a failing memory query must not fail training.
        pass
    return fields


class Metrics:
    """Append JSONL records, keeping only the committed prefix on resume."""

    def __init__(
        self,
        path: Path,
        *,
        tokens_per_step: int,
        resume_step: int | None = None,
        clock=time.perf_counter,
    ) -> None:
        self.path = Path(path)
        self.tokens_per_step = tokens_per_step
        self.start_step = resume_step or 0
        self.checkpoint_step = resume_step
        self._clock = clock
        self._started = self._clock()
        self._disabled = False
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._prepare(resume_step)
        except OSError as exc:
            self._disable(exc)

    def _prepare(self, resume_step: int | None) -> None:
        """Stream valid committed records into a replacement file.

        A crash may leave an incomplete last line; discard malformed lines
        without buffering the rest of the journal in memory.
        """
        tmp = self.path.with_name(self.path.name + ".tmp")
        try:
            with tmp.open("w", encoding="utf-8", newline="\n") as out:
                if resume_step is not None and self.path.is_file():
                    with self.path.open(encoding="utf-8", errors="replace") as previous:
                        for line in previous:
                            try:
                                record = json.loads(line)
                                step = record["step"]
                                if (
                                    type(step) is not int
                                    or not 0 <= step <= resume_step
                                ):
                                    continue
                                # Normalise old records and reject non-JSON NaNs.
                                safe = json.dumps(record, allow_nan=False)
                            except (KeyError, TypeError, ValueError):
                                continue
                            out.write(safe + "\n")
            os.replace(tmp, self.path)
        finally:
            tmp.unlink(missing_ok=True)

    def _disable(self, exc: OSError) -> None:
        self._disabled = True
        warnings.warn(f"Training metrics disabled: {exc}", RuntimeWarning, stacklevel=2)

    def record(
        self,
        event: str,
        step: int,
        *,
        plan: Plan,
        train_loss: float | None = None,
        val_loss: float | None = None,
        test_loss: float | None = None,
        lr: float | None = None,
        checkpoint_step: int | None = None,
    ) -> None:
        """Record one observation; steps always count completed updates.

        Throughput is the average processed token rate since this process
        started (never divide pre-resume tokens by the new process duration).
        RAM uses decimal GB, VRAM uses bytes, and unavailable values are null.
        """
        if self._disabled:
            return
        if checkpoint_step is not None:
            self.checkpoint_step = checkpoint_step
        elapsed = max(0.0, self._clock() - self._started)
        done = max(0, step - self.start_step)
        train_loss, val_loss, test_loss = (
            _finite(train_loss),
            _finite(val_loss),
            _finite(test_loss),
        )
        loss = next(
            (v for v in (test_loss, val_loss, train_loss) if v is not None), None
        )
        record = {
            "schema_version": 1,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "event": event,
            "step": step,
            "checkpoint_step": self.checkpoint_step,
            "processed_tokens": step * self.tokens_per_step,
            "tokens_per_step": self.tokens_per_step,
            "tokens_per_second": (
                _finite(done * self.tokens_per_step / elapsed)
                if done and elapsed
                else None
            ),
            "elapsed_seconds": elapsed,
            "loss": loss,
            "perplexity": _perplexity(loss),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "test_loss": test_loss,
            "train_perplexity": _perplexity(train_loss),
            "val_perplexity": _perplexity(val_loss),
            "test_perplexity": _perplexity(test_loss),
            "learning_rate": _finite(lr),
            "device": plan.device,
            "dtype": plan.dtype,
            "threads": plan.threads,
            "microbatch": plan.batch_size,
            "grad_accum": plan.grad_accum,
            "effective_batch": plan.batch_size * plan.grad_accum,
            "ram_rss_gb": _finite(resources.process_rss_gb()),
            "ram_available_gb": _finite(resources.available_ram_gb()),
            **_vram(plan.device),
        }
        try:
            with self.path.open("a", encoding="utf-8", newline="\n") as target:
                target.write(json.dumps(record, allow_nan=False) + "\n")
        except OSError as exc:
            self._disable(exc)
