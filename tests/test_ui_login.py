import http.client
import re
import threading

import pytest
from typer.testing import CliRunner

from flywheel.cli import app
from flywheel.ui import host, login
from flywheel.ui.login import COOKIE, MAX_FAILURES, PAUSE_S, SESSION_S, Login
from flywheel.ui.server import MAX_FORM, Server
from flywheel.ui.snapshot import Monitor

PUBLIC = "flywheel.example.com"
TOKEN = "t0ken-" * 8


@pytest.fixture
def clock(monkeypatch):
    now = [1_800_000_000.0]
    monkeypatch.setattr(login.time, "time", lambda: now[0])
    return now


@pytest.fixture
def config(ctx):
    return ctx.config.root / "configs" / "smoke.yaml"


@pytest.fixture
def server(config, monkeypatch):
    monkeypatch.setattr(host, "processes", lambda now: [])
    server = Server(0, Monitor([config], []), Login(PUBLIC, TOKEN))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def ask(server, method="GET", path="/", body=None, **headers):
    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
    sent = {k.replace("_", "-"): v for k, v in headers.items()}
    conn.request(method, path, body, {"Host": PUBLIC, **sent})
    response = conn.getresponse()
    text = response.read().decode()
    conn.close()
    return response, text


def log_in(server, token=TOKEN, **headers):
    return ask(server, "POST", "/login", f"token={token}", **headers)[0]


def test_the_jobs_need_a_session(server):
    response, body = ask(server, path="/jobs")
    assert response.status == 303 and response.getheader("Location") == "/login" and body == ""
    response = log_in(server)
    assert response.status == 303 and response.getheader("Location") == "/jobs"
    cookie = response.getheader("Set-Cookie").split(";")[0]
    response, body = ask(server, path="/jobs", Cookie=cookie)
    assert response.status == 200 and "smoke" in body


def test_no_public_page_reads_a_model(server, monkeypatch):
    monkeypatch.setattr(server.monitor, "read", lambda now: pytest.fail("read the registry"))
    for path in ("/", "/login", "/page.css", "/page.js", "/welcome.css"):
        response, body = ask(server, path=path)
        assert response.status == 200 and "smoke" not in body
    for path in ("/jobs", "/jobs/", "/jobs?x", "//jobs", "/configs"):
        assert ask(server, path=path)[0].status in (303, 404)
    assert 'href="/jobs"' in ask(server)[1]


def test_a_loopback_name_does_not_skip_the_login(server):
    local = f"127.0.0.1:{server.server_address[1]}"
    assert ask(server, path="/jobs", Host=local)[0].status == 303


def test_other_names_are_refused(server):
    for method, path in (("GET", "/"), ("GET", "/jobs"), ("POST", "/login")):
        assert ask(server, method, path, f"token={TOKEN}", Host="evil.example")[0].status == 403


def test_only_the_login_takes_a_post(server):
    assert ask(server, "POST", "/jobs", f"token={TOKEN}")[0].status == 405
    assert ask(server, "PUT", "/login", f"token={TOKEN}")[0].status == 405


@pytest.mark.parametrize("length", ["-1", "x", "", str(MAX_FORM + 1)])
def test_a_form_of_unknown_or_large_size_is_refused(server, length):
    assert ask(server, "POST", "/login", Content_Length=length)[0].status == 400


def test_the_cookie_is_locked_down(server):
    cookie = log_in(server).getheader("Set-Cookie")
    assert {"Path=/", "HttpOnly", "SameSite=Lax", "Secure"} <= set(cookie.split("; "))
    assert TOKEN not in cookie
    local = f"127.0.0.1:{server.server_address[1]}"
    assert "Secure" not in log_in(server, Host=local).getheader("Set-Cookie")


def test_a_session_ends_and_cannot_be_made_up(clock):
    gate = Login(PUBLIC, TOKEN)
    cookie = gate.cookie(True).split(";")[0]
    expires, signature = cookie.removeprefix(f"{COOKIE}=").split(".")
    assert gate.allows(cookie)
    later = f"{COOKIE}={int(expires) + 1}.{signature}"
    for bad in ("", "a=b", f"{COOKIE}=", f"{COOKIE}={expires}", f"{COOKIE}=x.é", later, "a/b=1"):
        assert not gate.allows(bad)
    assert not Login(PUBLIC, TOKEN + "new").allows(cookie)
    clock[0] += SESSION_S
    assert not gate.allows(cookie)


@pytest.mark.parametrize("other", ['a={"x":1}', "a=b c", "a/b=1", "a[0]=1", "bare", "a=é"])
def test_cookies_from_other_sites_do_not_end_the_session(other):
    gate = Login(PUBLIC, TOKEN)
    cookie = gate.cookie(True).split(";")[0]
    assert gate.allows(f"{other}; {cookie}") and gate.allows(f"{cookie}; {other}")
    assert gate.allows(f"{COOKIE}=stale.0; {cookie}")
    assert not gate.allows(other)


def test_spaces_around_a_pasted_token_are_ignored(server):
    assert log_in(server, f"+{TOKEN}+").status == 303


def test_wrong_tokens_pause_only_that_caller(server, clock):
    for _ in range(MAX_FAILURES):
        response = log_in(server, "wrong", CF_Connecting_IP="203.0.113.1")
        assert response.status == 401 and response.getheader("Set-Cookie") is None
    assert log_in(server, CF_Connecting_IP="203.0.113.1").status == 429
    assert log_in(server, CF_Connecting_IP="203.0.113.2").status == 303
    clock[0] += PAUSE_S
    assert log_in(server, CF_Connecting_IP="203.0.113.1").status == 303


def test_the_token_is_never_repeated(server, capfd):
    for token in (TOKEN, TOKEN + "x"):
        response, body = ask(server, "POST", "/login", f"token={token}")
        assert TOKEN not in body + str(response.getheaders())
    out = capfd.readouterr()
    assert TOKEN not in out.out + out.err


def test_only_the_login_page_may_submit_a_form(server):
    welcome, form = (
        ask(server, path=p)[0].getheader("Content-Security-Policy") for p in ("/", "/login")
    )
    assert "form-action 'none'" in welcome and "form-action 'self'" in form
    assert form.startswith("default-src 'none'") and "unsafe" not in form


def test_the_public_pages_have_nothing_the_policy_blocks(server):
    for path in ("/", "/login"):
        assert not re.search(r"style=|<style|<script|<img", ask(server, path=path)[1])


def ui(config, *args, env):
    return CliRunner().invoke(app, ["ui", "-c", str(config), *args], env=env)


def test_a_public_name_needs_a_token(config, monkeypatch):
    monkeypatch.setattr("flywheel.ui.server.Server", lambda *a: pytest.fail("it started"))
    name, variable = ("--public-host", PUBLIC), ("--token-env", "UI_TOKEN")
    assert ui(config, *name, env={}).exit_code == 2
    assert ui(config, *variable, env={"UI_TOKEN": TOKEN}).exit_code == 2
    for weak in ("", "short"):
        assert ui(config, *name, *variable, env={"UI_TOKEN": weak}).exit_code == 2


def test_the_command_passes_the_login_on(config, monkeypatch):
    seen = []

    class Stopped:
        def __init__(self, port, monitor, gate):
            seen.append(gate)

        def serve_forever(self):
            raise KeyboardInterrupt

        def server_close(self):
            pass

    monkeypatch.setattr("flywheel.ui.server.Server", Stopped)
    options = ("--public-host", PUBLIC, "--token-env", "UI_TOKEN")
    result = ui(config, *options, env={"UI_TOKEN": TOKEN})
    assert result.exit_code == 0 and TOKEN not in result.output
    assert (seen[0].public_host, seen[0].token) == (PUBLIC, TOKEN)
