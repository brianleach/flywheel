"""The logging proxy in front of a model server.

Forwards OpenAI-compatible requests to the backend server, counts tokens for
the scoreboard, and logs each request/response pair for collect to ingest.
Logging goes to runs/<model>/traffic/<date>.jsonl, or to a URL sink when the
data policy allows remote logging.
"""

import json
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx

from flywheel.policy import DataPolicy, require_allowed, require_loopback_bind

PROBE_HEADER = "X-Flywheel-Probe"


class TrafficLog:
    def __init__(self, directory: Path | None, sink: str | None, policy: DataPolicy):
        if sink:
            require_allowed(policy, sink, "traffic log sink")
        self.directory = directory
        self.sink = httpx.Client(timeout=10, follow_redirects=False) if sink else None
        self.sink_url = sink
        self.lock = threading.Lock()

    def write(self, record: dict) -> None:
        if self.sink:
            self.sink.post(self.sink_url, json=record)
            return
        if self.directory is None:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"{time.strftime('%Y-%m-%d')}.jsonl"
        with self.lock, open(path, "a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def assemble_stream(chunks: bytes) -> dict:
    """A chat.completion body rebuilt from SSE chunks, for the log."""
    content, usage = [], None
    for line in chunks.decode(errors="replace").splitlines():
        if not line.startswith("data:") or line.strip() == "data: [DONE]":
            continue
        try:
            event = json.loads(line[5:])
        except json.JSONDecodeError:
            continue
        for choice in event.get("choices") or []:
            content.append((choice.get("delta") or {}).get("content") or "")
        usage = event.get("usage") or usage
    body = {"choices": [{"message": {"role": "assistant", "content": "".join(content)}}]}
    if usage:
        body["usage"] = usage
    return body


def make_proxy(
    host: str,
    port: int,
    upstream: str,
    model_name: str,
    log: TrafficLog | None,
    on_served: Callable[[int, int], None],
) -> ThreadingHTTPServer:
    require_loopback_bind(host)
    client = httpx.Client(base_url=upstream, timeout=None)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _reply(self, status: int, body: bytes, content_type="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            response = client.get(self.path)
            self._reply(response.status_code, response.content)

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            try:
                request = json.loads(raw)
            except json.JSONDecodeError:
                self._reply(400, b'{"error":"invalid_json"}')
                return
            request.setdefault("model", model_name)
            started = time.time()
            if request.get("stream"):
                body, status = self._stream(request)
            else:
                response = client.post(self.path, json=request)
                status = response.status_code
                self._reply(status, response.content)
                body = response.json() if status == 200 else None
            if status != 200 or body is None:
                return
            usage = body.get("usage") or {}
            on_served(usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))
            if log is not None and self.path.endswith("/chat/completions"):
                log.write(
                    {
                        "ts": started,
                        "model": model_name,
                        "latency_s": round(time.time() - started, 3),
                        "probe": self.headers.get(PROBE_HEADER) == "1",
                        "request": request,
                        "response": body,
                    }
                )

        def _stream(self, request):
            buffered = bytearray()
            with client.stream("POST", self.path, json=request) as response:
                self.send_response(response.status_code)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                for chunk in response.iter_bytes():
                    buffered += chunk
                    self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                return assemble_stream(bytes(buffered)), response.status_code

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer((host, port), Handler)
