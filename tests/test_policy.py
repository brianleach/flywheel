import pytest

from flywheel.policy import (
    PolicyViolation,
    is_loopback_url,
    require_allowed,
    require_loopback_bind,
)


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:11434/v1",
        "http://localhost:8080",
        "http://[::1]:9000/",
        "http://127.3.2.1/",
    ],
)
def test_loopback_urls(url):
    assert is_loopback_url(url)
    require_allowed("local-only", url, "teacher")


@pytest.mark.parametrize(
    "url",
    [
        "https://api.openai.com/v1",
        "http://192.168.1.20:11434/v1",
        "http://10.0.0.1/",
        "http://localhost.evil.com/",
        "http://127.0.0.1.nip.io/",
        "file:///etc/passwd",
        "not a url",
    ],
)
def test_remote_urls_are_refused_under_local_only(url):
    assert not is_loopback_url(url)
    with pytest.raises(PolicyViolation):
        require_allowed("local-only", url, "teacher")


def test_allow_remote_allows_anything():
    require_allowed("allow-remote", "https://api.openai.com/v1", "teacher")


def test_unknown_policy_fails_closed():
    with pytest.raises(PolicyViolation):
        require_allowed("whatever", "http://127.0.0.1/", "teacher")


def test_servers_bind_loopback_only():
    require_loopback_bind("127.0.0.1")
    with pytest.raises(PolicyViolation):
        require_loopback_bind("0.0.0.0")
