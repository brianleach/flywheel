import socket

import httpx
import pytest

from flywheel.capture import start_capture, stop_capture
from flywheel.datasets import read_jsonl
from flywheel.proxy import PROBE_HEADER, SHADOW_HEADER
from flywheel.sources import traffic_dir


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_capture_logs_requests_without_a_model_and_ignores_probes(ctx):
    ctx.config.serve.port = free_port()
    lines = []
    servers = start_capture([ctx.config], log=lines.append)
    url = f"http://127.0.0.1:{ctx.config.serve.port}/v1/chat/completions"
    try:
        assert any(str(ctx.config.serve.port) in line for line in lines)
        shadow = httpx.post(
            url,
            json={"messages": [{"role": "user", "content": "What is jade?"}]},
            headers={SHADOW_HEADER: "1"},
        )
        assert shadow.status_code == 202
        live = httpx.post(url, json={"messages": [{"role": "user", "content": "What is onyx?"}]})
        assert live.status_code == 503
        probe = httpx.post(
            url,
            json={"messages": [{"role": "user", "content": "Say hello."}]},
            headers={PROBE_HEADER: "1"},
        )
        assert probe.status_code == 503
    finally:
        stop_capture(servers)
    records = list(read_jsonl(next(traffic_dir(ctx.config).glob("*.jsonl"))))
    assert len(records) == 2
    assert records[0]["shadow"] is True and records[0]["unavailable"] is True
    assert records[0]["request"]["messages"][0]["content"] == "What is jade?"
    assert records[0]["response"] is None
    assert records[1]["shadow"] is False
    assert records[1]["request"]["messages"][0]["content"] == "What is onyx?"


def test_capture_enforces_the_serve_api_key(ctx, monkeypatch):
    monkeypatch.setenv("FLYWHEEL_TEST_KEY", "s3cret")
    ctx.config.serve.api_key_env = "FLYWHEEL_TEST_KEY"
    ctx.config.serve.port = free_port()
    servers = start_capture([ctx.config], log=lambda _: None)
    url = f"http://127.0.0.1:{ctx.config.serve.port}/v1/chat/completions"
    try:
        question = {"messages": [{"role": "user", "content": "What is jade?"}]}
        refused = httpx.post(url, json=question, headers={SHADOW_HEADER: "1"})
        assert refused.status_code == 401
        allowed = httpx.post(
            url,
            json=question,
            headers={SHADOW_HEADER: "1", "Authorization": "Bearer s3cret"},
        )
        assert allowed.status_code == 202
    finally:
        stop_capture(servers)
    records = list(read_jsonl(next(traffic_dir(ctx.config).glob("*.jsonl"))))
    assert len(records) == 1


def test_capture_refuses_to_start_when_its_key_variable_is_unset(ctx, monkeypatch):
    ctx.config.serve.api_key_env = "FLYWHEEL_TEST_KEY"
    monkeypatch.delenv("FLYWHEEL_TEST_KEY", raising=False)
    with pytest.raises(RuntimeError, match="FLYWHEEL_TEST_KEY"):
        start_capture([ctx.config], log=lambda _: None)
