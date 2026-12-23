"""Serves the jobs page on 127.0.0.1. GET and HEAD only, no actions."""

import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from flywheel.ui.page import render
from flywheel.ui.snapshot import Monitor

HOST = "127.0.0.1"
KEEP_S = 2.0
"""One read serves every request within this time, however many tabs are open."""
HEADERS = {
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; "
    "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "Cache-Control": "no-store",
}
FILES = {"/page.css": "text/css", "/page.js": "text/javascript"}


class Server(ThreadingHTTPServer):
    def __init__(self, port: int, monitor: Monitor):
        super().__init__((HOST, port), Handler)
        bound = self.server_address[1]
        self.hosts = {f"{HOST}:{bound}", f"localhost:{bound}"}
        self.monitor = monitor
        self.lock = threading.Lock()
        self.page, self.read_at = b"", float("-inf")

    def current_page(self) -> bytes:
        with self.lock:
            if time.monotonic() - self.read_at >= KEEP_S:
                now = time.time()
                self.page = render(self.monitor.read(now), now).encode()
                self.read_at = time.monotonic()
            return self.page

    def handle_error(self, request, client_address):
        # The default prints a traceback, and an error's text can quote data.
        print(f"ui: request failed ({sys.exc_info()[0].__name__})", file=sys.stderr)


class Handler(BaseHTTPRequestHandler):
    server: Server
    server_version = "flywheel"
    sys_version = ""
    timeout = 10

    def _reply(self, status: int, body: bytes, content_type: str = "text/plain"):
        self.send_response(status)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        for name, value in HEADERS.items():
            self.send_header(name, value)
        if status == 405:
            self.send_header("Allow", "GET, HEAD")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_error(self, code, message=None, explain=None):
        self._reply(code, b"bad request\n")

    def _known_host(self) -> bool:
        """A site that points its own name at 127.0.0.1 still sends that name."""
        if self.headers.get_all("Host", []) in [[h] for h in self.server.hosts]:
            return True
        self._reply(403, b"open this page at 127.0.0.1 or localhost\n")
        return False

    def do_GET(self):
        if not self._known_host():
            return
        if self.path == "/":
            self._reply(200, self.server.current_page(), "text/html")
        elif self.path in FILES:
            body = (Path(__file__).parent / self.path[1:]).read_bytes()
            self._reply(200, body, FILES[self.path])
        else:
            self._reply(404, b"not found\n")

    do_HEAD = do_GET

    def _refuse(self):
        if self._known_host():
            self._reply(405, b"this page only reads\n")

    def __getattr__(self, name: str):
        # The base class looks up do_<METHOD>; every method not defined above ends here.
        if name.startswith("do_"):
            return self._refuse
        raise AttributeError(name)

    def log_message(self, *args):
        pass
