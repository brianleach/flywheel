"""The logging proxy in front of a model server.

Forwards OpenAI-compatible requests to the backend server, counts tokens for
the scoreboard, and logs each request/response pair for collect to ingest.
Logging goes to runs/<model>/traffic/<date>.jsonl, or to a URL sink when the
data policy allows remote logging.
"""

import hmac
import json
import queue
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx

from flywheel.policy import DataPolicy, require_allowed, require_loopback_bind

PROBE_HEADER = "X-Flywheel-Probe"
SHADOW_HEADER = "X-Flywheel-Shadow"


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
    api_key: str | None,
    shadow_queue: int,
    defaults: dict | None = None,
) -> ThreadingHTTPServer:
    """A request with SHADOW_HEADER is answered 202 at once and generated
    later, one at a time: a shadow caller only wants the answer logged, and
    must not wait out a slow local model (or a tunnel's idle timeout).

    `defaults` are added to a completion request that leaves them out or sends
    null. They are logged with it, so the log shows how the answer was sampled."""
    require_loopback_bind(host)
    client = httpx.Client(base_url=upstream, timeout=None)
    shadow: queue.Queue = queue.Queue(maxsize=shadow_queue)

    def record(path, request, body, started, probe, shadowed):
        usage = body.get("usage") or {}
        on_served(usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))
        if log is not None and path.endswith("/chat/completions"):
            log.write(
                {
                    "ts": started,
                    "model": model_name,
                    "latency_s": round(time.time() - started, 3),
                    "probe": probe,
                    "shadow": shadowed,
                    "request": request,
                    "response": body,
                }
            )

    def drain():
        while True:
            path, request, started = shadow.get()
            # A shadow copy may end with the site's own answer: the reference
            # for training, logged with the request but never sent upstream.
            messages = list(request.get("messages") or [])
            while messages and messages[-1].get("role") == "assistant":
                messages.pop()
            try:
                response = client.post(
                    path, json={**request, "messages": messages, "stream": False}
                )
                if response.status_code == 200:
                    record(path, request, response.json(), started, False, True)
            except httpx.HTTPError:
                pass
            finally:
                shadow.task_done()

    threading.Thread(target=drain, daemon=True).start()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _reply(self, status: int, body: bytes, content_type="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self) -> bool:
            if api_key is None:
                return True
            if hmac.compare_digest(self.headers.get("Authorization", ""), f"Bearer {api_key}"):
                return True
            self._reply(401, b'{"error":"unauthorized"}')
            return False

        def do_GET(self):
            if not self._authorized():
                return
            if self.path.rstrip("/").endswith("/models"):
                # Only the served model: the upstream (ollama) lists every model it has.
                listing = {"object": "list", "data": [{"id": model_name, "object": "model"}]}
                self._reply(200, json.dumps(listing).encode())
                return
            response = client.get(self.path)
            self._reply(response.status_code, response.content)

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if not self._authorized():
                return
            try:
                request = json.loads(raw)
            except json.JSONDecodeError:
                self._reply(400, b'{"error":"invalid_json"}')
                return
            request["model"] = model_name
            if self.path.endswith("/completions"):
                missing = {k: v for k, v in (defaults or {}).items() if request.get(k) is None}
                request.update(missing)
            started = time.time()
            if self.headers.get(SHADOW_HEADER) == "1":
                try:
                    shadow.put_nowait((self.path, request, started))
                except queue.Full:
                    self._reply(429, b'{"error":"shadow_queue_full"}')
                    return
                self._reply(202, b'{"queued":true}')
                return
            if request.get("stream"):
                body, status = self._stream(request)
            else:
                response = client.post(self.path, json=request)
                status = response.status_code
                self._reply(status, response.content)
                body = response.json() if status == 200 else None
            if status != 200 or body is None:
                return
            record(self.path, request, body, started, self.headers.get(PROBE_HEADER) == "1", False)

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
