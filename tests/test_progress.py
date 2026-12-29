import io
import sys

from tritkit.training.progress import Progress


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_progress_line_shows_step_loss_lr_rate_and_eta():
    clock = FakeClock()
    out = io.StringIO()
    progress = Progress(
        total=100,
        start_step=40,
        tokens_per_step=100,
        stream=out,
        enabled=True,
        color=False,
        refresh=0,
        clock=clock,
    )
    progress.start()
    clock.now = 2.0
    progress.update(42, 1.5, 1e-3)
    progress.stop(clear=False)

    text = out.getvalue()
    assert "42/100" in text
    assert "42%" in text
    assert "loss 1.5000" in text
    assert "lr 1.00e-03" in text
    assert "100 tok/s" in text
    assert "ETA 00:58" in text
    assert text.count("\r") >= 2


def test_spinner_advances_between_renders():
    out = io.StringIO()
    progress = Progress(
        total=10,
        stream=out,
        enabled=True,
        color=False,
        refresh=0,
    )
    progress.start()
    first = out.getvalue()
    progress.update(1, 1.0, 1e-3)
    second = out.getvalue()[len(first) :]
    assert first.startswith("\r|")
    assert second.startswith("\r/")


def test_progress_eta_and_rate_are_unknown_before_any_step():
    progress = Progress(
        total=10,
        stream=io.StringIO(),
        enabled=True,
        color=False,
        refresh=0,
    )
    assert progress.eta_seconds() is None
    assert progress.tokens_per_second() is None
    assert "ETA --:--" in progress.line()
    assert "-- tok/s" in progress.line()


def test_paused_clears_the_line_with_spaces():
    out = io.StringIO()
    progress = Progress(
        total=10,
        stream=out,
        enabled=True,
        color=False,
        refresh=0,
    )
    progress.start()
    progress.update(1, 1.0, 1e-3)
    before = len(out.getvalue())
    with progress.paused():
        pass
    cleared = out.getvalue()[before:]
    assert cleared.startswith("\r")
    assert cleared.endswith("\r")
    assert set(cleared[1:-1]) <= {" "}


def test_stop_clears_the_line_and_is_idempotent():
    out = io.StringIO()
    progress = Progress(
        total=10,
        stream=out,
        enabled=True,
        color=False,
        refresh=0,
    )
    progress.start()
    progress.stop()
    after_first = len(out.getvalue())
    progress.stop()
    assert len(out.getvalue()) == after_first
    assert out.getvalue().endswith("\r")


def test_disabled_progress_writes_nothing():
    out = io.StringIO()
    progress = Progress(
        total=10,
        stream=out,
        enabled=False,
        refresh=0,
    )
    with progress:
        progress.update(5, 1.0, 1e-3)
        with progress.paused():
            pass
    assert out.getvalue() == ""


def test_progress_auto_disables_when_stderr_is_not_a_tty(monkeypatch):
    out = io.StringIO()
    monkeypatch.setattr(sys, "stderr", out)
    progress = Progress(total=10, enabled=True, refresh=0)
    with progress:
        progress.update(5, 1.0, 1e-3)
    assert not progress.enabled
    assert out.getvalue() == ""


def test_color_adds_ansi_only_when_requested():
    out = io.StringIO()
    progress = Progress(
        total=10,
        stream=out,
        enabled=True,
        color=True,
        refresh=0,
    )
    progress.start()
    progress.stop(clear=False)
    text = out.getvalue()
    assert "\x1b[36m" in text and "\x1b[0m" in text
