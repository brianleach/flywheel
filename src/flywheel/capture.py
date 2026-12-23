"""The log-only proxy that keeps traffic flowing while the GPU trains.

It listens on each config's serve port, logs non-probe requests to the
traffic files without loading a model, answers shadow requests 202 and live
requests 503. The site falls back to its own model for live traffic; shadow
traffic is still captured for the next collect.
"""

import contextlib
import hmac
import json
import os
import signal
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from flywheel.config import Config
from flywheel.policy import require_loopback_bind
from flywheel.proxy import PROBE_HEADER, SHADOW_HEADER, TrafficLog
from flywheel.sources import traffic_dir


def make_capture(config: Config) -> ThreadingHTTPServer:
    require_loopback_bind(config.serve.host)
    api_key = None
    if config.serve.api_key_env:
        api_key = os.environ.get(config.serve.api_key_env)
        if not api_key:
            raise RuntimeError(
                f"serve.api_key_env names {config.serve.api_key_env}, which is not set"
            )
    traffic = None
    if config.serve.log.enabled:
        traffic = TrafficLog(traffic_dir(config), config.serve.log.sink, config.data_policy)
    model = config.name

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _reply(self, status: int, body: bytes):
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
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
            self._reply(503, b'{"error":"draining"}')

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if not self._authorized():
                return
            if self.headers.get(PROBE_HEADER) == "1":
                self._reply(503, b'{"error":"draining"}')
                return
            try:
                request = json.loads(raw)
            except json.JSONDecodeError:
                self._reply(400, b'{"error":"invalid_json"}')
                return
            shadow = self.headers.get(SHADOW_HEADER) == "1"
            if traffic is not None:
                traffic.write(
                    {
                        "ts": time.time(),
                        "model": model,
                        "latency_s": 0.0,
                        "probe": False,
                        "shadow": shadow,
                        "unavailable": True,
                        "request": request,
                        "response": None,
                    }
                )
            if shadow:
                self._reply(202, b'{"queued":true}')
            else:
                self._reply(503, b'{"error":"draining"}')

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer((config.serve.host, config.serve.port), Handler)


def start_capture(
    configs: list[Config], log: Callable[[str], None] = print
) -> list[ThreadingHTTPServer]:
    servers = []
    seen_ports = set()
    for config in configs:
        if config.serve.port in seen_ports:
            continue
        seen_ports.add(config.serve.port)
        server = make_capture(config)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        log(f"capture: {config.name} on {config.serve.host}:{config.serve.port}")
        servers.append(server)
    return servers


def stop_capture(servers: list[ThreadingHTTPServer]) -> None:
    for server in servers:
        server.shutdown()
        server.server_close()


@contextlib.contextmanager
def capturing(configs: Sequence[Config], log: Callable[[str], None]) -> Iterator[None]:
    """Capture while the block runs. A proxy that cannot start is reported and
    skipped: losing some traffic must not cost the night's training."""
    servers = []
    for config in configs:
        try:
            servers += start_capture([config], log)
        except (OSError, RuntimeError) as e:
            log(f"capture: {config.name} not captured: {e}")
    try:
        yield
    finally:
        stop_capture(servers)


def run_capture(configs: list[Config], log: Callable[[str], None] = print) -> None:
    servers = start_capture(configs, log)
    stop = threading.Event()
    previous = signal.signal(signal.SIGTERM, lambda *_: stop.set())
    try:
        while not stop.wait(1):
            pass
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGTERM, previous)
        stop_capture(servers)
