"""Tests for the preflight checks that talk to ollama and powerprofilesctl."""

import json
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from flywheel import preflight


@pytest.fixture
def ollama_url():
    body = json.dumps({"models": [{"name": "m:latest"}, {"size": 1}]}).encode()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/api/ps"
    server.shutdown()
    server.server_close()
    thread.join()


def test_ollama_loaded_names_the_models_the_server_reports(ollama_url, monkeypatch):
    real_urlopen = preflight.urllib.request.urlopen
    call = {}

    def record(url, timeout=None):
        call["url"] = url
        call["timeout"] = timeout
        return real_urlopen(url, timeout=timeout)

    monkeypatch.setattr(preflight.urllib.request, "urlopen", record)

    assert preflight.ollama_loaded(ollama_url) == ["m:latest", "?"]
    assert call == {"url": ollama_url, "timeout": 2}


def test_ollama_loaded_is_empty_when_the_socket_refuses(monkeypatch):
    def refuse(url, timeout=None):
        raise ConnectionRefusedError("refused")

    monkeypatch.setattr(preflight.urllib.request, "urlopen", refuse)

    assert preflight.ollama_loaded("http://127.0.0.1:1/api/ps") == []


def test_power_profile_strips_the_command_output(monkeypatch):
    call = {}

    def fake_run(cmd, **kwargs):
        call["cmd"] = cmd
        call.update(kwargs)
        return subprocess.CompletedProcess(cmd, 0, stdout="performance\n", stderr="")

    monkeypatch.setattr(preflight.subprocess, "run", fake_run)

    assert preflight.power_profile() == "performance"
    assert call == {
        "cmd": ["powerprofilesctl", "get"],
        "capture_output": True,
        "text": True,
        "timeout": 5,
    }


def test_power_profile_is_none_without_powerprofilesctl(monkeypatch):
    def fake_run(cmd, **kwargs):
        raise FileNotFoundError(cmd[0])

    monkeypatch.setattr(preflight.subprocess, "run", fake_run)

    assert preflight.power_profile() is None


def test_pid_alive_is_false_for_a_dead_pid_and_true_for_one_we_cannot_signal(monkeypatch):
    def fake_kill(pid, sig):
        assert sig == 0
        if pid == 4242:
            raise ProcessLookupError(pid)
        raise PermissionError(pid)

    monkeypatch.setattr(preflight.os, "kill", fake_kill)

    assert preflight.pid_alive(4242) is False
    assert preflight.pid_alive(1) is True


def test_running_servers_skips_pidfiles_whose_process_is_gone(tmp_path, monkeypatch):
    (tmp_path / "dead").mkdir()
    (tmp_path / "dead" / "serve.pid").write_text("4242\n")
    (tmp_path / "live").mkdir()
    (tmp_path / "live" / "serve.pid").write_text("1 extra\n")

    def fake_kill(pid, sig):
        if pid == 4242:
            raise ProcessLookupError(pid)
        raise PermissionError(pid)

    monkeypatch.setattr(preflight.os, "kill", fake_kill)

    assert preflight.running_servers(tmp_path) == [tmp_path / "live" / "serve.pid"]
