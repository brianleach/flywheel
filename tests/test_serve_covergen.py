import signal

from flywheel.stages import serve as serve_module
from flywheel.stages.serve import pidfile, stop_serving


def test_stop_serving_without_a_pidfile_reports_nothing_to_stop(ctx):
    assert stop_serving(ctx) is False


def test_stop_serving_signals_the_recorded_pid(ctx, monkeypatch):
    sent = []
    monkeypatch.setattr(serve_module.os, "kill", lambda pid, sig: sent.append((pid, sig)))
    pidfile(ctx).parent.mkdir(parents=True, exist_ok=True)
    pidfile(ctx).write_text("4242\n")
    assert stop_serving(ctx) is True
    assert sent == [(4242, signal.SIGTERM)]
    assert pidfile(ctx).read_text() == "4242\n"


def test_stop_serving_clears_a_pidfile_whose_process_is_gone(ctx, monkeypatch):
    def gone(pid, sig):
        raise ProcessLookupError(pid)

    monkeypatch.setattr(serve_module.os, "kill", gone)
    pidfile(ctx).parent.mkdir(parents=True, exist_ok=True)
    pidfile(ctx).write_text("4242\n")
    assert stop_serving(ctx) is False
    assert not pidfile(ctx).exists()
