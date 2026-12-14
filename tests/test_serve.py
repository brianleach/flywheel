import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from flywheel.datasets import read_jsonl
from flywheel.policy import PolicyViolation
from flywheel.proxy import SHADOW_HEADER, TrafficLog, assemble_stream, make_proxy
from flywheel.sources import traffic_dir
from flywheel.stages import serve as serve_module
from flywheel.stages.collect import collect
from flywheel.stages.serve import pidfile, serve


class Upstream(BaseHTTPRequestHandler):
    def do_GET(self):
        self._json({"data": [{"id": "m"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        question = body["messages"][-1]["content"]
        self._json(
            {
                "choices": [{"message": {"role": "assistant", "content": f"echo {question}"}}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3},
            }
        )

    def _json(self, payload):
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def upstream():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


@pytest.fixture
def fake_server(monkeypatch, upstream):
    class FakeServer:
        def __init__(self, *args, **kwargs):
            self.url = upstream
            self.stopped = False

        def start(self):
            return self

        def stop(self):
            self.stopped = True

    monkeypatch.setattr(serve_module, "ModelServer", FakeServer)


def free_port():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_serve_check_answers_a_probe_and_counts_tokens(ctx, fake_server):
    ctx.config.serve.port = free_port()
    result = serve(ctx, check=True)
    assert result == {"ref": "base", "checked": True}
    session = ctx.registry.query("SELECT * FROM serve_sessions")[0]
    assert session["requests"] == 1 and session["completion_tokens"] == 3
    assert session["ended"] is not None
    assert not pidfile(ctx).exists()
    records = list(read_jsonl(next(traffic_dir(ctx.config).glob("*.jsonl"))))
    assert records[0]["probe"] is True


def test_served_traffic_feeds_collect_but_probes_do_not(ctx, fake_server, upstream):
    ctx.config.serve.port = free_port()
    serve(ctx, check=True)
    log = TrafficLog(traffic_dir(ctx.config), None, "local-only")
    proxy = make_proxy("127.0.0.1", 0, upstream, "smoke:base", log, lambda p, c: None, None, 10)
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{proxy.server_address[1]}/v1/chat/completions"
    reply = httpx.post(url, json={"messages": [{"role": "user", "content": "What is jade?"}]})
    assert reply.json()["choices"][0]["message"]["content"] == "echo What is jade?"
    proxy.shutdown()
    result = collect(ctx)
    assert result["rows"] == 15  # 14 from the fixture, one served request, no probe


def test_serve_runs_until_its_time_is_up(ctx, fake_server):
    ctx.config.serve.port = free_port()
    assert serve(ctx, seconds=0.2)["seconds"] == 0.2
    assert not pidfile(ctx).exists()


def test_local_only_refuses_a_remote_log_sink_past_config_validation(ctx, fake_server):
    ctx.config.serve.log.sink = "https://logs.example.com/ingest"
    with pytest.raises(PolicyViolation):
        serve(ctx, check=True)


def test_proxy_binds_loopback_only(upstream):
    with pytest.raises(PolicyViolation):
        make_proxy("0.0.0.0", 0, upstream, "m", None, lambda p, c: None, None, 10)


def test_assemble_stream():
    chunks = (
        b'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n'
        b'data: {"choices":[{"delta":{"content":"lo"}}],"usage":{"completion_tokens":2}}\n\n'
        b"data: [DONE]\n\n"
    )
    body = assemble_stream(chunks)
    assert body["choices"][0]["message"]["content"] == "Hello"
    assert body["usage"]["completion_tokens"] == 2


def test_serve_refuses_beside_a_training_run(ctx, fake_server):
    import os

    lock = ctx.config.runs_dir / "train.pid"
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text(str(os.getpid()))
    with pytest.raises(RuntimeError, match="training run"):
        serve(ctx, check=True)


def proxy_url(upstream, log=None, api_key=None, shadow_queue=10):
    proxy = make_proxy("127.0.0.1", 0, upstream, "m", log, lambda p, c: None, api_key, shadow_queue)
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    return proxy, f"http://127.0.0.1:{proxy.server_address[1]}/v1/chat/completions"


QUESTION = {"messages": [{"role": "user", "content": "What is jade?"}]}


def test_proxy_with_a_key_refuses_requests_without_it(upstream):
    proxy, url = proxy_url(upstream, api_key="s3cret")
    assert httpx.post(url, json=QUESTION).status_code == 401
    assert (
        httpx.post(url, json=QUESTION, headers={"Authorization": "Bearer nope"}).status_code == 401
    )
    assert httpx.get(url.replace("/chat/completions", "/models")).status_code == 401
    ok = httpx.post(url, json=QUESTION, headers={"Authorization": "Bearer s3cret"})
    assert ok.status_code == 200
    proxy.shutdown()


def test_shadow_requests_are_queued_then_answered_and_logged(ctx, upstream):
    log = TrafficLog(traffic_dir(ctx.config), None, "local-only")
    proxy, url = proxy_url(upstream, log)
    reply = httpx.post(url, json={**QUESTION, "stream": True}, headers={SHADOW_HEADER: "1"})
    assert reply.status_code == 202
    for _ in range(50):
        if list(traffic_dir(ctx.config).glob("*.jsonl")):
            break
        time.sleep(0.05)
    record = next(read_jsonl(next(traffic_dir(ctx.config).glob("*.jsonl"))))
    assert record["shadow"] is True
    assert record["response"]["choices"][0]["message"]["content"] == "echo What is jade?"
    proxy.shutdown()


def test_a_shadow_copy_is_answered_without_the_sites_answer(ctx, upstream):
    log = TrafficLog(traffic_dir(ctx.config), None, "local-only")
    proxy, url = proxy_url(upstream, log)
    turns = [*QUESTION["messages"], {"role": "assistant", "content": "A green stone."}]
    assert (
        httpx.post(url, json={"messages": turns}, headers={SHADOW_HEADER: "1"}).status_code == 202
    )
    for _ in range(50):
        if list(traffic_dir(ctx.config).glob("*.jsonl")):
            break
        time.sleep(0.05)
    record = next(read_jsonl(next(traffic_dir(ctx.config).glob("*.jsonl"))))
    assert record["response"]["choices"][0]["message"]["content"] == "echo What is jade?"
    assert record["request"]["messages"] == turns
    proxy.shutdown()


def test_a_full_shadow_queue_refuses_with_429():
    import socket

    silent = socket.socket()  # accepts connections and never answers: the queue backs up
    silent.bind(("127.0.0.1", 0))
    silent.listen()
    proxy, url = proxy_url(f"http://127.0.0.1:{silent.getsockname()[1]}", shadow_queue=1)
    shadow = {SHADOW_HEADER: "1"}
    statuses = [httpx.post(url, json=QUESTION, headers=shadow).status_code for _ in range(4)]
    assert statuses[0] == 202 and statuses[-1] == 429
    proxy.shutdown()
    silent.close()


def test_serve_refuses_to_start_when_its_key_variable_is_unset(ctx, fake_server, monkeypatch):
    ctx.config.serve.api_key_env = "FLYWHEEL_TEST_KEY"
    monkeypatch.delenv("FLYWHEEL_TEST_KEY", raising=False)
    with pytest.raises(RuntimeError, match="FLYWHEEL_TEST_KEY"):
        serve(ctx, check=True)


def test_proxy_lists_only_the_served_model(upstream):
    proxy, url = proxy_url(upstream)
    listing = httpx.get(url.replace("/chat/completions", "/models")).json()
    assert [m["id"] for m in listing["data"]] == ["m"]
    proxy.shutdown()
