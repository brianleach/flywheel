"""data_policy enforcement.

`local-only` means nothing leaves this machine: every client that talks to a
URL (teacher labeler, judge, log sink) calls `require_allowed` when it is
built, not only when the config is validated, so a config assembled in code
cannot slip past the check.
"""

import ipaddress
from typing import Literal
from urllib.parse import urlsplit

DataPolicy = Literal["local-only", "allow-remote"]

LOOPBACK_NAMES = {"localhost"}


class PolicyViolation(RuntimeError):
    pass


def is_loopback_url(url: str) -> bool:
    parts = urlsplit(url)
    host = parts.hostname
    if parts.scheme not in {"http", "https"} or not host:
        return False
    if host in LOOPBACK_NAMES:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def require_allowed(policy: DataPolicy, url: str, purpose: str) -> None:
    if policy == "allow-remote":
        return
    if policy != "local-only":
        raise PolicyViolation(f"unknown data_policy {policy!r}")
    if not is_loopback_url(url):
        raise PolicyViolation(
            f"data_policy is local-only: refusing remote {purpose} at {url}. "
            "Only 127.0.0.1, ::1 and localhost are allowed."
        )


def require_loopback_bind(host: str) -> None:
    """Model servers bind to loopback only, whatever the data policy."""
    if not is_loopback_url(f"http://{host}/"):
        raise PolicyViolation(f"refusing to bind a model server to {host}; use 127.0.0.1")
