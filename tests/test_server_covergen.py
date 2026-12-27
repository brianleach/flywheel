"""Tests for the backend model server process wrapper."""

import subprocess
from types import SimpleNamespace

import httpx
import pytest

from flywheel import server


class FakeProc:
    """Stand-in for subprocess.Popen; records the lifecycle calls made against it."""

    def __init__(self, exit_code=None, wait_hangs=False):
        self.returncode = exit_code
        self.wait_hangs = wait_hangs
        self.terminated = False
        self.killed = False
        self.wait_timeouts = []

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        self.wait_timeouts.append(timeout)
        if self.wait_hangs and timeout is not None:
            raise subprocess.TimeoutExpired("m", timeout)
        self.returncode = 0
        return 0

    def kill(self):
        self.killed = True


@pytest.fixture
def backend():
    return SimpleNamespace(
        server_command=lambda adapter, host, port, name: ["m", "serve", "--model", name],
        env=lambda: {"FLYWHEEL": "1"},
    )


def test_start_returns_once_the_models_probe_answers(backend, monkeypatch, tmp_path):
    log_path = tmp_path / "logs" / "server.log"
    proc = FakeProc()
    popen_call = {}
    probes = []
    hosts = []

    def fake_popen(command, **kwargs):
        popen_call["command"] = command
        popen_call.update(kwargs)
        return proc

    def fake_get(url, timeout):
        probes.append((url, timeout))
        return httpx.Response(200)

    monkeypatch.setattr(server, "require_loopback_bind", hosts.append)
    monkeypatch.setattr(server.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(server.httpx, "get", fake_get)

    with server.ModelServer(backend, None, "127.0.0.1", 0, "m", log_path, 5.0) as srv:
        assert hosts == ["127.0.0.1"]
        assert srv.url == "http://127.0.0.1:0"
        assert srv.command == ["m", "serve", "--model", "m"]
        assert popen_call["command"] == ["m", "serve", "--model", "m"]
        assert popen_call["env"] == {"FLYWHEEL": "1"}
        assert popen_call["stdout"].name == str(log_path)
        assert probes == [("http://127.0.0.1:0/v1/models", 2)]
        assert proc.terminated is False

    assert proc.terminated is True
    assert proc.wait_timeouts == [30]
    popen_call["stdout"].close()


def test_start_raises_when_the_process_exits_before_the_first_probe(backend, monkeypatch, tmp_path):
    log_path = tmp_path / "server.log"
    monkeypatch.setattr(server.subprocess, "Popen", lambda command, **kwargs: FakeProc(exit_code=3))

    srv = server.ModelServer(backend, None, "127.0.0.1", 0, "m", log_path, 5.0)
    with pytest.raises(server.ServerError, match="model server exited 3"):
        srv.start()


def test_start_times_out_and_kills_a_process_that_ignores_terminate(backend, monkeypatch, tmp_path):
    log_path = tmp_path / "server.log"
    proc = FakeProc(wait_hangs=True)
    clock = [0.0]

    def fake_get(url, timeout):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(server.subprocess, "Popen", lambda command, **kwargs: proc)
    monkeypatch.setattr(server.httpx, "get", fake_get)
    monkeypatch.setattr(
        server,
        "time",
        SimpleNamespace(monotonic=lambda: clock[-1], sleep=lambda s: clock.append(clock[-1] + s)),
    )

    srv = server.ModelServer(backend, None, "127.0.0.1", 0, "m", log_path, 3.0)
    with pytest.raises(server.ServerError, match="model server not ready after 3.0s"):
        srv.start()

    assert clock[-1] == 3.0
    assert proc.terminated is True
    assert proc.killed is True
    assert proc.wait_timeouts == [30, None]
