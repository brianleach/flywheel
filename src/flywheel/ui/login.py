"""The login in front of the jobs page when it is reachable from outside: one
token, a signed session cookie, and a pause after repeated wrong tokens."""

import hashlib
import hmac
import threading
import time

COOKIE = "flywheel_ui"
SESSION_S = 30 * 24 * 3600
MIN_TOKEN = 32
MAX_FAILURES = 5
PAUSE_S = 600


def _equal(a: str, b: str) -> bool:
    # Bytes, because compare_digest raises on a str that is not ASCII.
    return hmac.compare_digest(a.encode(), b.encode())


class Login:
    def __init__(self, public_host: str, token: str):
        if len(token) < MIN_TOKEN:
            raise ValueError(f"the token needs at least {MIN_TOKEN} characters")
        self.public_host = public_host
        self.token = token
        # A cookie never carries the token, and a new token ends every session.
        self.key = hashlib.sha256(b"flywheel ui session v1\0" + token.encode()).digest()
        self.lock = threading.Lock()
        self.failures: dict[str, list[float]] = {}

    def _signed(self, expires: str) -> str:
        return hmac.new(self.key, expires.encode(), hashlib.sha256).hexdigest()

    def cookie(self, secure: bool) -> str:
        expires = str(int(time.time()) + SESSION_S)
        # Lax, so a link to the page from a chat arrives logged in.
        value = f"{COOKIE}={expires}.{self._signed(expires)}; Path=/; HttpOnly; SameSite=Lax"
        return f"{value}; Max-Age={SESSION_S}" + ("; Secure" if secure else "")

    def allows(self, header: str) -> bool:
        # Not SimpleCookie: it drops every cookie when another site on the same
        # domain has set one it cannot read.
        for pair in header.split(";"):
            name, _, value = pair.strip().partition("=")
            expires, _, signature = value.partition(".")
            if name == COOKIE and _equal(signature, self._signed(expires)):
                return int(expires) > time.time()
        return False

    def attempt(self, caller: str, token: str) -> int:
        """The HTTP status of a login attempt: 303 let in, 401 wrong, 429 wait."""
        now = time.time()
        with self.lock:
            self.failures = {
                who: recent
                for who, times in self.failures.items()
                if (recent := [t for t in times if now - t < PAUSE_S])
            }
            if len(self.failures.get(caller, [])) >= MAX_FAILURES:
                return 429
            if _equal(token, self.token):
                self.failures.pop(caller, None)
                return 303
            self.failures.setdefault(caller, []).append(now)
            return 401
