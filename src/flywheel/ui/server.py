"""Serves the jobs page on 127.0.0.1. It has no actions. With a login, a tunnel
can put it on a public name: the jobs move to /jobs behind the token, and /
says what flywheel is."""

import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

from flywheel.ui.login import Login
from flywheel.ui.page import render
from flywheel.ui.snapshot import Monitor
from flywheel.ui.welcome import WELCOME, login_page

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
LOGIN_HEADERS = {
    "Content-Security-Policy": HEADERS["Content-Security-Policy"].replace(
        "form-action 'none'", "form-action 'self'"
    )
}
FILES = {"/page.css": "text/css", "/page.js": "text/javascript"}
PUBLIC_FILES = {**FILES, "/welcome.css": "text/css"}
MAX_FORM = 1024


class Server(ThreadingHTTPServer):
    def __init__(self, port: int, monitor: Monitor, login: Login | None):
        super().__init__((HOST, port), Handler)
        bound = self.server_address[1]
        self.hosts = {f"{HOST}:{bound}", f"localhost:{bound}"}
        self.login = login
        if login is not None:
            self.hosts.add(login.public_host)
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

    def _reply(
        self,
        status: int,
        body: bytes,
        content_type: str = "text/plain",
        extra: dict[str, str] | None = None,
    ):
        self.send_response(status)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        for name, value in {**HEADERS, **(extra or {})}.items():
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
        login = self.server.login
        files = PUBLIC_FILES if login else FILES
        if self.path == ("/jobs" if login else "/"):
            if login and not login.allows(self.headers.get("Cookie", "")):
                self._reply(303, b"", extra={"Location": "/login"})
            else:
                self._reply(200, self.server.current_page(), "text/html")
        elif self.path in files:
            body = (Path(__file__).parent / self.path[1:]).read_bytes()
            self._reply(200, body, files[self.path])
        elif login and self.path == "/":
            self._reply(200, WELCOME.encode(), "text/html")
        elif login and self.path == "/login":
            self._reply(200, login_page(200).encode(), "text/html", LOGIN_HEADERS)
        else:
            self._reply(404, b"not found\n")

    do_HEAD = do_GET

    def do_POST(self):
        login = self.server.login
        if login is None or self.path != "/login":
            self._refuse()
            return
        if not self._known_host():
            return
        length = self.headers.get("Content-Length", "")
        if not (length.isascii() and length.isdigit() and int(length) <= MAX_FORM):
            self._reply(400, b"bad request\n")
            return
        form = parse_qs(self.rfile.read(int(length)).decode(errors="replace"))
        # Behind a tunnel every connection comes from this machine; the edge
        # names the real caller. It only decides whose attempts are counted.
        caller = self.headers.get("CF-Connecting-IP", self.client_address[0])
        status = login.attempt(caller, form.get("token", [""])[0].strip())
        if status == 303:
            secure = self.headers["Host"] == login.public_host
            extra = {"Location": "/jobs", "Set-Cookie": login.cookie(secure)}
            self._reply(303, b"", extra=extra)
        else:
            self._reply(status, login_page(status).encode(), "text/html", LOGIN_HEADERS)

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
