"""Spec for the proxy's handling of a malformed POST body."""

import http.client
import http.server
import json
import threading

import pytest

from flywheel.proxy import make_proxy


@pytest.fixture
def proxy():
    served: list[tuple[int, int]] = []
    server = make_proxy(
        host="127.0.0.1",
        port=0,
        upstream="http://127.0.0.1:1",
        model_name="m",
        log=None,
        on_served=lambda prompt, completion: served.append((prompt, completion)),
        api_key=None,
        shadow_queue=4,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server, served
    server.shutdown()
    server.server_close()
    thread.join()


def test_post_with_malformed_json_is_rejected_and_connection_stays_usable(proxy):
    server, served = proxy
    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=30)

    conn.request("POST", "/v1/chat/completions", body=b"{not json")
    first = conn.getresponse()
    assert first.status == 400
    assert json.loads(first.read()) == {"error": "invalid_json"}

    # The handler returned instead of falling through, so the connection lives on.
    conn.request("POST", "/v1/chat/completions", body=b'{"messages": [}')
    second = conn.getresponse()
    assert second.status == 400
    assert json.loads(second.read()) == {"error": "invalid_json"}
    conn.close()

    # A rejected request never reaches the upstream, so no tokens are counted.
    assert served == []


def test_streamed_log_skips_the_malformed_sse_event_and_keeps_the_rest():
    body = (
        b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
        b"data: {oops\n\n"
        b'data: {"choices":[{"delta":{"content":" there"}}],'
        b'"usage":{"prompt_tokens":5,"completion_tokens":7}}\n\n'
        b"data: [DONE]\n\n"
    )

    class Upstream(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    records: list[dict] = []
    served: list[tuple[int, int]] = []
    logged = threading.Event()

    class Log:
        def write(self, record):
            records.append(record)
            logged.set()

    upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    server = make_proxy(
        host="127.0.0.1",
        port=0,
        upstream=f"http://127.0.0.1:{upstream.server_address[1]}",
        model_name="m",
        log=Log(),
        on_served=lambda prompt, completion: served.append((prompt, completion)),
        api_key=None,
        shadow_queue=4,
    )
    threads = [
        threading.Thread(target=upstream.serve_forever, daemon=True),
        threading.Thread(target=server.serve_forever, daemon=True),
    ]
    for thread in threads:
        thread.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=30)
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=json.dumps({"messages": [{"role": "user", "content": "q"}], "stream": True}),
        )
        response = conn.getresponse()
        assert response.status == 200
        response.read()
        conn.close()
        logged.wait(30)
    finally:
        for running in (server, upstream):
            running.shutdown()
            running.server_close()
        for thread in threads:
            thread.join()

    # The unparsable "data: {oops" event is dropped; the deltas around it still join up.
    assert records[0]["response"] == {
        "choices": [{"message": {"role": "assistant", "content": "hi there"}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 7},
    }
    assert served == [(5, 7)]
