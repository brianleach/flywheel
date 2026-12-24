import socket

import httpx

from flywheel.capture import start_capture, stop_capture


def test_capture_drains_get_requests_and_refuses_unauthorized_ones(ctx, monkeypatch):
    monkeypatch.setenv("FLYWHEEL_TEST_KEY", "s3cret")
    ctx.config.serve.api_key_env = "FLYWHEEL_TEST_KEY"
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        ctx.config.serve.port = s.getsockname()[1]
    servers = start_capture([ctx.config], log=lambda _: None)
    url = f"http://127.0.0.1:{ctx.config.serve.port}/v1/models"
    try:
        refused = httpx.get(url)
        assert refused.status_code == 401
        assert refused.json() == {"error": "unauthorized"}
        draining = httpx.get(url, headers={"Authorization": "Bearer s3cret"})
        assert draining.status_code == 503
        assert draining.json() == {"error": "draining"}
    finally:
        stop_capture(servers)


def test_run_capture_stops_on_interrupt_and_restores_the_sigterm_handler(ctx, monkeypatch):
    import signal
    import threading

    from flywheel import capture

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        ctx.config.serve.port = s.getsockname()[1]

    waits = []

    class FakeEvent:
        def wait(self, timeout=None):
            waits.append(timeout)
            if len(waits) > 1:
                raise KeyboardInterrupt
            return False

    class FakeThreading:
        Thread = threading.Thread
        Event = FakeEvent

    monkeypatch.setattr(capture, "threading", FakeThreading)
    before = signal.getsignal(signal.SIGTERM)
    lines = []

    capture.run_capture([ctx.config], log=lines.append)

    host, port = ctx.config.serve.host, ctx.config.serve.port
    assert lines == [f"capture: {ctx.config.name} on {host}:{port}"]
    assert waits == [1, 1]
    assert signal.getsignal(signal.SIGTERM) is before
    with socket.socket() as s:
        s.bind(("127.0.0.1", port))
