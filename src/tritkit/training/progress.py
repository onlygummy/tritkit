"""A lightweight one-line terminal progress display.

The training loop is synchronous, so a line drawn only after a step would sit
still while that step runs. A small daemon thread redraws the same line a few
times per second, which is enough to show the process is alive without adding
a terminal UI dependency.

The display is only enabled on a TTY. Redirected output, CI logs and captured
streams stay line-based and clean.
"""

from __future__ import annotations

import math
import os
import sys
import threading
import time
from contextlib import contextmanager
from typing import TextIO

from ..utils import format_duration

SPINNER = ("|", "/", "-", "\\")
BAR_WIDTH = 10
REFRESH_SECONDS = 0.1
_CYAN = "\x1b[36m"
_RESET = "\x1b[0m"


def is_tty(stream: TextIO | None = None) -> bool:
    """Whether `stream` (stderr by default) can animate in place."""
    target = sys.stderr if stream is None else stream
    try:
        return bool(target.isatty())
    except Exception:
        return False


def supports_color(
    stream: TextIO | None = None, env: dict[str, str] | None = None
) -> bool:
    """Best-effort colour detection that respects NO_COLOR and dumb terms."""
    target = sys.stderr if stream is None else stream
    if not is_tty(target):
        return False
    values = os.environ if env is None else env
    if values.get("NO_COLOR") is not None or values.get("TERM") == "dumb":
        return False
    if os.name == "nt":
        return bool(
            values.get("WT_SESSION")
            or values.get("ANSICON")
            or values.get("TERM_PROGRAM")
            or values.get("ConEmuANSI") == "ON"
            or values.get("TERM")
        )
    return True


class Progress:
    """One redrawn status line with spinner, throughput and ETA."""

    def __init__(
        self,
        total: int,
        *,
        start_step: int = 0,
        tokens_per_step: int = 0,
        stream: TextIO | None = None,
        enabled: bool = True,
        color: bool | None = None,
        refresh: float = REFRESH_SECONDS,
        clock=time.perf_counter,
        spinner: tuple[str, ...] = SPINNER,
        bar_width: int = BAR_WIDTH,
    ) -> None:
        self.total = max(1, int(total))
        self.start_step = max(0, int(start_step))
        self.step = self.start_step
        self.tokens_per_step = max(0, int(tokens_per_step))
        self.loss = float("nan")
        self.lr = float("nan")

        provided = stream is not None
        self._stream = sys.stderr if stream is None else stream
        self.enabled = bool(enabled)
        if self.enabled and not provided and not is_tty(self._stream):
            self.enabled = False

        if color is None:
            self.color = self.enabled and supports_color(self._stream)
        else:
            self.color = bool(color) and self.enabled

        self._refresh = max(0.0, float(refresh))
        self._clock = clock
        self._spinner = spinner or SPINNER
        self._bar_width = max(1, int(bar_width))
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._frame = 0
        self._last_width = 0
        self._started_at: float | None = None
        self._stopped = False

    def __enter__(self) -> Progress:
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    def start(self) -> None:
        """Draw the initial line and start the redraw thread."""
        if not self.enabled or self._started_at is not None:
            return
        with self._lock:
            self._started_at = self._clock()
            self._render_locked()
        if self._refresh > 0:
            self._thread = threading.Thread(
                target=self._tick, name="tritkit-progress", daemon=True
            )
            self._thread.start()

    def update(self, step: int, loss: float, lr: float) -> None:
        """Record a finished step and redraw immediately."""
        self.step = max(self.start_step, int(step))
        self.loss = float(loss)
        self.lr = float(lr)
        if not self.enabled:
            return
        with self._lock:
            self._frame += 1
            self._render_locked()

    @contextmanager
    def paused(self):
        """Clear the line while a permanent log line is printed."""
        if not self.enabled:
            yield
            return
        with self._lock:
            self._clear_locked()
            yield

    def stop(self, *, clear: bool = True) -> None:
        """Stop redrawing and optionally wipe the line from the terminal."""
        if not self.enabled or self._stopped:
            return
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=max(0.5, self._refresh * 4))
        with self._lock:
            if self._stopped:
                return
            self._stopped = True
            if clear:
                self._clear_locked()

    def elapsed(self) -> float:
        if self._started_at is None:
            return 0.0
        return max(0.0, self._clock() - self._started_at)

    def eta_seconds(self) -> float | None:
        """Remaining time at the average pace since this process started."""
        done = self.step - self.start_step
        elapsed = self.elapsed()
        if done <= 0 or elapsed <= 0:
            return None
        remaining = max(0, self.total - self.step)
        return elapsed * remaining / done

    def tokens_per_second(self) -> float | None:
        done = self.step - self.start_step
        elapsed = self.elapsed()
        if done <= 0 or elapsed <= 0 or self.tokens_per_step <= 0:
            return None
        return self.tokens_per_step * done / elapsed

    def line(self) -> str:
        """The current status line without carriage-return framing."""
        frame = self._spinner[self._frame % len(self._spinner)]
        if self.color:
            frame = f"{_CYAN}{frame}{_RESET}"
        fraction = min(1.0, max(0.0, self.step / self.total))
        filled = int(round(fraction * self._bar_width))
        bar = "#" * filled + "-" * (self._bar_width - filled)
        percent = int(fraction * 100)
        loss = "--" if not math.isfinite(self.loss) else f"{self.loss:.4f}"
        lr = "--" if not math.isfinite(self.lr) else f"{self.lr:.2e}"
        rate = self.tokens_per_second()
        if rate is None:
            rate_text = "-- tok/s"
        elif rate >= 1000:
            rate_text = f"{rate / 1000:.1f}k tok/s"
        else:
            rate_text = f"{rate:.0f} tok/s"
        eta = self.eta_seconds()
        eta_text = "--:--" if eta is None else format_duration(eta)
        return " | ".join(
            (
                f"{frame} {self.step:>4}/{self.total} [{bar}] {percent:>3}%",
                f"loss {loss}",
                f"lr {lr}",
                rate_text,
                f"ETA {eta_text}",
            )
        )

    def _tick(self) -> None:
        while not self._stop_event.wait(self._refresh):
            with self._lock:
                if self._stopped:
                    return
                self._frame += 1
                self._render_locked()

    def _render_locked(self) -> None:
        if not self.enabled or self._stopped or self._started_at is None:
            return
        text = self.line()
        width = len(text)
        pad = max(0, self._last_width - width)
        self._stream.write("\r" + text + " " * pad)
        self._stream.flush()
        self._last_width = max(self._last_width, width)

    def _clear_locked(self) -> None:
        if self._last_width <= 0:
            return
        self._stream.write("\r" + " " * self._last_width + "\r")
        self._stream.flush()
        self._last_width = 0
