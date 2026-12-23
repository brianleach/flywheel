import http.client
import json
import os
import re
import shutil
import socket
import sqlite3
import threading
from pathlib import Path

import pytest
import yaml
from conftest import write_jsonl
from typer.testing import CliRunner

from flywheel.cli import app
from flywheel.registry import BASE, Registry
from flywheel.stages.gate import promote
from flywheel.ui import host, progress
from flywheel.ui.page import render
from flywheel.ui.progress import ProgressReader
from flywheel.ui.server import Server
from flywheel.ui.snapshot import Monitor, ReadOnlyRegistry

MARKER = "PLANTED-7f3a"
NOW = 1_800_000_000.0


@pytest.fixture(autouse=True)
def procs(monkeypatch):
    """The process table the page sees; empty unless a test adds to it."""
    table = []
    monkeypatch.setattr(host, "processes", lambda now: list(table))
    return table


@pytest.fixture
def config(ctx):
    return ctx.config.root / "configs" / "smoke.yaml"


def show(config, now=NOW, monitor=None):
    monitor = monitor or Monitor([config], [])
    return render(monitor.read(now), now)


def text(html):
    return " ".join(re.sub(r"<[^>]+>", " ", html).split())


def stage(reg, name, started, ended=None, status="running", details=None):
    sid = reg.start_stage("smoke", name)
    reg.execute(
        "UPDATE stage_runs SET status=?, started=?, ended=?, details=? WHERE id=?",
        (status, started, ended, json.dumps(details or {}), sid),
    )
    return sid


def write_log(run_dir, lines, when, mode="a"):
    with open(run_dir / "train.log", mode) as f:
        f.write(lines)
    os.utime(run_dir / "train.log", (when, when))


def step(n, total=40):
    return json.dumps({"step": n, "steps": total, "loss": 1.25}) + "\n"


@pytest.fixture
def training(ctx, config, procs):
    """A live train stage that started 1000 s before NOW, on a 40 step run."""
    started = NOW - 1000
    run_dir = ctx.config.artifacts_dir / "runs" / "smoke-r1"
    (run_dir / "data").mkdir(parents=True)
    os.utime(run_dir / "data", (started + 5, started + 5))
    ctx.config.runs_dir.mkdir(parents=True, exist_ok=True)
    params = {"steps": 40, "train": {"hyperparameters": {"save_steps": 10}}}
    ctx.registry.upsert_run("smoke-r1", "smoke", "d", "torch", "running", run_dir, params)
    ctx.registry.execute("UPDATE runs SET created=?", (started + 5,))
    stage(ctx.registry, "train", started)
    procs.append(host.Process(7, started - 60, f"python /x/bin/flywheel night -c {config}"))
    return run_dir


def reader(run_dir, backend="torch", steps=40, save_steps=None, started=0.0, resumed=False):
    return ProgressReader(run_dir, backend, steps, save_steps, started, resumed)


# running now


def test_a_live_train_stage_shows_step_percent_and_time_left(config, training):
    monitor = Monitor([config], [])
    write_log(training, "train rows 90 (skipped 0 over 256 tokens)\n" + step(5), NOW - 300)
    page = text(show(config, NOW - 299, monitor))
    assert "12% step 5 of 40" in page and "smoke-r1" in page
    assert "Time left estimating" in page
    write_log(training, step(6) + step(7) + step(8), NOW)
    page = text(show(config, NOW, monitor))
    # 3 steps in 300 s, 32 to go
    assert "step 8 of 40" in page and "Time left about 53 min" in page
    assert "Running for 16 min" in page and "Last progress under 1 s ago" in page


def test_two_steps_are_not_enough_for_an_estimate(tmp_path):
    r = reader(tmp_path)
    write_log(tmp_path, step(1), 100)
    r.read(100)
    write_log(tmp_path, step(2) + step(3), 120)
    assert r.read(120).left is None
    write_log(tmp_path, step(4), 130)
    assert r.read(130).left == 360


def test_steps_before_a_resume_do_not_change_the_rate(tmp_path):
    write_log(tmp_path, "".join(step(i) for i in range(1, 15)), 50)
    r = reader(tmp_path, started=100, resumed=True)
    assert r.read(101).step is None  # nothing written by this attempt yet
    write_log(tmp_path, "Loading weights\n", 110)
    assert r.read(110).step is None  # step 14 is the earlier attempt's
    write_log(tmp_path, "train rows 90 (skipped 0 over 9 tokens)\nresuming after step 10/40\n", 200)
    at = r.read(200)
    assert (at.step, at.total, at.left) == (10, 40, None)
    write_log(tmp_path, step(11), 1000)
    assert r.read(1000).left is None
    write_log(tmp_path, step(12) + step(13) + step(14), 1300)
    assert r.read(1300).left == 26 * 100


def test_a_checkpoint_from_this_attempt_gives_an_estimate_at_once(tmp_path):
    write_log(tmp_path, "".join(step(i) for i in range(1, 15)), 500)
    (tmp_path / "resume.pt").write_bytes(b"")
    os.utime(tmp_path / "resume.pt", (100, 100))
    assert reader(tmp_path, save_steps=10, started=50).read(500).left == 26 * 100
    assert reader(tmp_path, save_steps=10, started=200).read(500).left is None


def test_a_step_going_backwards_starts_the_rate_again(tmp_path):
    r = reader(tmp_path, backend="mlx")
    write_log(tmp_path, "  10    1.234    512\n", 100)
    r.read(100)
    write_log(tmp_path, "  20    1.234    512\n", 200)
    assert r.read(200).left == 200
    write_log(tmp_path, "  10    1.234    512\n", 900)
    assert r.read(900).left is None


def test_a_stalled_run_loses_its_estimate(tmp_path):
    r = reader(tmp_path)
    write_log(tmp_path, step(1), 100)
    r.read(100)
    write_log(tmp_path, step(5), 140)
    assert r.read(145).left == 345
    late = r.read(200)
    assert late.stalled and late.left is None


def test_the_last_step_is_not_a_stall(tmp_path):
    r = reader(tmp_path)
    write_log(tmp_path, step(36), 100)
    r.read(100)
    write_log(tmp_path, step(40), 140)
    assert not r.read(1000).stalled


@pytest.mark.parametrize(
    "line",
    [
        "  10    1.234 ↓    512    5.0k\n",
        "  10    val 2.500    1.00s\n",
        "Iter 10: Train loss 1.234, Learning Rate 1.0e-05\n",
    ],
)
def test_mlx_progress_lines(tmp_path, line):
    write_log(tmp_path, "Starting training\n" + line, 100)
    at = reader(tmp_path, backend="mlx").read(101)
    assert (at.step, at.total) == (10, 40)


def test_a_half_written_line_is_ignored(tmp_path):
    r = reader(tmp_path)
    write_log(tmp_path, step(1), 100)
    r.read(100)
    write_log(tmp_path, step(5) + '{"step": 6, "ste', 140)
    at = r.read(140)
    # The file's time belongs to the half line, so step 5 is not timed.
    assert (at.step, at.left) == (5, None)


def test_a_long_log_is_read_from_its_tail_and_only_when_it_changed(tmp_path, monkeypatch):
    write_log(tmp_path, "x" * 5_000_000 + "\n" + step(1) + step(2), 100)
    lines, whole, _ = progress.tail(tmp_path / "train.log")
    assert whole and sum(map(len, lines)) <= progress.TAIL_BYTES
    calls = []
    real = progress.tail
    monkeypatch.setattr(progress, "tail", lambda p: calls.append(p) or real(p))
    r = reader(tmp_path)
    assert r.read(100).step == r.read(101).step == 2
    assert len(calls) == 1


def test_an_older_unfinished_run_is_not_taken_for_this_stages_run(config, training):
    os.utime(training / "data", (NOW - 5000, NOW - 5000))
    page = text(show(config))
    assert "preparing the data" in page and "smoke-r1" not in page


def test_a_dead_process_is_never_shown_as_running(config, training, procs):
    write_log(training, step(5), NOW - 300)
    procs.clear()
    page = text(show(config))
    assert "Training: stopped without finishing" in page
    assert "step 5" not in page and "Running for" not in page
    assert "Stopped without finishing" in page.split("Past runs")[1]


def test_a_later_process_does_not_own_an_older_row(ctx, config, training, procs):
    (ctx.config.runs_dir / "train.pid").write_text("7\n")
    procs[:] = [host.Process(7, NOW - 10, f"flywheel night -c {config}")]
    assert "Training: stopped without finishing" in text(show(config))


def test_the_pidfile_finds_a_trainer_started_another_way(ctx, config, training, procs):
    procs[:] = [host.Process(7, NOW - 2000, "python my_schedule.py")]
    assert "stopped without finishing" in text(show(config))
    (ctx.config.runs_dir / "train.pid").write_text("7\n")
    assert "stopped without finishing" not in text(show(config))


def test_without_ps_a_run_is_not_claimed_to_be_running(config, training, monkeypatch):
    monkeypatch.setattr(host, "processes", lambda now: None)
    page = text(show(config))
    assert "this machine cannot confirm it" in page and "Running for" not in page


def test_a_cycle_between_stages(ctx, config, procs):
    stage(ctx.registry, "collect", NOW - 50, NOW - 40, "succeeded")
    assert "Nothing is running." in text(show(config))
    procs.append(host.Process(7, NOW - 60, f"flywheel night -c other.yaml -c {config}"))
    assert "no stage is active for this model right now" in text(show(config))


def test_stages_without_steps_say_so(ctx, config, procs):
    procs.append(host.Process(7, NOW - 60, f"flywheel run -c {config} --stage gate"))
    stage(ctx.registry, "gate", NOW - 50)
    page = text(show(config))
    assert "Testing against the champion" in page and "does not record any" in page


@pytest.mark.parametrize(
    ("command", "stage_name", "named"),
    [
        ("/v/bin/python /v/bin/flywheel night -c configs/a.yaml", "all", True),
        ("flywheel run --config=/p/configs/a.yaml --stage serve", "serve", True),
        ("flywheel run -c /p/configs/a.yaml", "all", True),
        ("sh -c 'exec timeout 8h flywheel drain -c a.yaml'", "all", True),
        ("flywheel night -c /other/configs/a.yaml -c /p/configs/aa.yaml", "all", False),
        ("flywheel ui -c /p/configs/a.yaml", None, True),
        ("vim /p/configs/a.yaml", None, True),
    ],
)
def test_matching_a_command_line(command, stage_name, named):
    assert host.job_stage(command) == stage_name
    assert host.names_config(command, Path("/p/configs/a.yaml")) is named


def test_ps_is_read_as_start_times(monkeypatch):
    out = "    1 2-03:04:05 /sbin/init\n   20      01:30 flywheel night -c a.yaml\n"
    monkeypatch.undo()
    monkeypatch.setattr(host, "_output", lambda command: out)
    first, second = host.processes(1_000_000)
    assert first.started == 1_000_000 - (2 * 86400 + 3 * 3600 + 4 * 60 + 5)
    assert (second.pid, second.started, second.command) == (
        20, 999_910, "flywheel night -c a.yaml",
    )  # fmt: skip


# up next


@pytest.fixture
def systemctl(monkeypatch, config):
    calls = []

    def output(command):
        calls.append(command)
        if "list-timers" in command:
            row = {"next": (NOW + 3600) * 1e6, "unit": "nightly.timer", "activates": "n.service"}
            return json.dumps([row, {"next": None, "unit": "b.timer", "activates": "b.service"}])
        return f"ExecStart={{ argv[]=/bin/flywheel night -c {config} --key {MARKER} ; }}"

    monkeypatch.setattr(host.shutil, "which", lambda name: "/bin/systemctl")
    monkeypatch.setattr(host, "_output", output)
    return calls


def test_up_next_shows_the_named_timer_that_runs_this_config(config, systemctl):
    monitor = Monitor([config], ["nightly.timer"])
    page = show(config, NOW, monitor)
    assert "Up next" in page and "nightly" in page and MARKER not in page
    asked = len(systemctl)
    show(config, NOW + 30, monitor)
    assert len(systemctl) == asked
    show(config, NOW + 61, monitor)
    assert len(systemctl) > asked


def test_up_next_is_left_out_when_there_is_nothing_to_say(config, systemctl, monkeypatch):
    assert "Up next" not in show(config) and systemctl == []
    timers = ["nightly.timer"]
    other = config.with_name("other.yaml")
    shutil.copy(config, other)
    assert "Up next" not in show(other, NOW, Monitor([other], timers))
    monkeypatch.setattr(host.shutil, "which", lambda name: None)
    assert "Up next" not in show(config, NOW, Monitor([config], timers))


def test_a_timer_name_cannot_be_an_option(config):
    assert host.timer_unit("nightly") == "nightly.timer"
    with pytest.raises(ValueError):
        host.timer_unit("--root=/x")
    result = CliRunner().invoke(app, ["ui", "-c", str(config), "--timer=--root"])
    assert result.exit_code == 2


# past runs


def test_past_runs_show_the_error_type_only(ctx, config):
    reg = ctx.registry
    stage(reg, "collect", NOW - 900, NOW - 890, "succeeded", {"rows": 3})
    stage(reg, "train", NOW - 880, NOW - 870, "succeeded", {"run": None, "skipped": True})
    stage(reg, "label", NOW - 800, NOW - 700, "failed", {"error": f"ValueError('{MARKER}')"})
    stage(reg, "gate", NOW - 600, NOW - 500, "failed", {"error": "SystemExit(143)"})
    stage(reg, "serve", NOW - 400, NOW - 300, "failed", {"error": f"1 bad {MARKER}(x)"})
    page = text(show(config))
    assert "Finished" in page and "Nothing new to do" in page
    assert "Failed (ValueError)" in page and "Stopped early (SystemExit)" in page
    assert "Failed (unknown error)" in page and MARKER not in page


# results


def decide(reg, run, champion, passed, details=None):
    action = "pending_approval" if passed else "rejected"
    reg.record_decision("smoke", run, champion, 0.6, 0.55, 0.01, passed, action, MARKER, details)


def test_results_and_the_approve_command(ctx, config):
    reg = ctx.registry
    details = {
        "metric": "token_f1", "delta": 0.05, "interval": [0.02, 0.08],
        "traffic": {"rows": 40, "preferred": 0.61, "interval": [0.05, 0.4]},
    }  # fmt: skip
    decide(reg, "smoke-a", BASE, False)
    decide(reg, "smoke-b", BASE, True, details)
    page = text(show(config))
    command = f"flywheel promote smoke-b -c {config} --approve"
    assert "Champion: the untuned base model" in page
    assert "Rejected by the gate" in page and "Waiting for approval" in page
    assert "+0.050 (95% interval +0.020 to +0.080)" in page
    assert "preferred 61% of the time on 40 prompts" in page
    assert command in page and MARKER not in page
    result = CliRunner().invoke(app, command.split()[1:])
    assert result.exit_code == 0 and reg.champion("smoke") == "smoke-b"
    page = text(show(config))
    assert "Approved" in page and "--approve" not in page


def test_only_what_promote_would_accept_is_waiting(ctx, config):
    reg = ctx.registry
    decide(reg, "smoke-a", BASE, True)
    promote(ctx, "smoke-a", approve=False)
    decide(reg, "smoke-b", BASE, True)
    decide(reg, "smoke-c", BASE, True)
    promote(ctx, "smoke-b", approve=True)
    page = text(show(config))
    assert "Declined" in page and "Passed against an earlier champion" in page
    assert "Waiting for approval" not in page and "--approve" not in page


def test_a_registry_from_before_gate_details(ctx, config):
    decide(ctx.registry, "smoke-a", BASE, True)
    ctx.registry.execute("ALTER TABLE gate_decisions DROP COLUMN details")
    assert "+0.050 (no interval recorded)" in text(show(config))


# real use


def request(prompt, **extra):
    messages = [{"role": "user", "content": prompt}]
    return {"ts": 1.0, "request": {"messages": messages}, "response": None, **extra}


def test_real_use_counts_distinct_prompts_without_probes(ctx, config):
    log = ctx.config.runs_dir / "traffic" / "2026-12-01.jsonl"
    rows = [request("a"), request("a"), request("b"), request("hello", probe=True)]
    write_jsonl(log, rows)
    monitor = Monitor([config], [])
    assert "2 different prompts" in text(show(config, NOW, monitor))
    with open(log, "a") as f:
        f.write("not json\n[]\n" + json.dumps(request("c")) + "\n" + '{"request": {"mes')
    assert "3 different prompts" in text(show(config, NOW, monitor))
    with open(log, "a") as f:
        f.write('sages": [{"role": "user", "content": "d"}]}}\n')
    assert "4 different prompts" in text(show(config, NOW, monitor))
    assert "Held out" not in show(config)


def test_traffic_already_counted_is_not_read_again(ctx, config):
    log = write_jsonl(ctx.config.runs_dir / "traffic" / "d.jsonl", [request("aaa")])
    monitor = Monitor([config], [])
    show(config, NOW, monitor)
    log.write_text(log.read_text().replace("aaa", "bbb") + json.dumps(request("c")) + "\n")
    show(config, NOW, monitor)
    keys = next(iter(monitor.models[0].traffic.files.values()))[3]
    task = ctx.task
    assert task.key(task.from_traffic(request("aaa"))) in keys
    assert task.key(task.from_traffic(request("bbb"))) not in keys


def test_held_out_rows_against_the_minimum(make_config):
    judge = {"base_url": "http://127.0.0.1:1/v1", "model": "j"}
    cfg = make_config(traffic_eval={"fraction": 0.5, "size": 50, "judge": judge, "min_rows": 30})
    config = cfg.root / "configs" / "smoke.yaml"
    reg = Registry(cfg.db_path)
    reg.add_dataset("smoke", "traffic-eval", "h", "/x", 12)
    assert "12 of the 30 needed (too few" in text(show(config))
    reg.add_dataset("smoke", "traffic-eval", "h2", "/x", 30)
    assert "30 of the 30 needed (enough" in text(show(config))


# one model's problem stays its own


def test_a_problem_with_one_model_leaves_the_others(ctx, config, tmp_path):
    bad = tmp_path / "configs" / "bad.yaml"
    bad.write_text(f"name: bad\ntrain: {{env: {{KEY: [{MARKER}]}}}}\n")
    fresh = tmp_path / "fresh" / "configs" / "fresh.yaml"
    fresh.parent.mkdir(parents=True)
    raw = yaml.safe_load(config.read_text())
    fresh.write_text(yaml.safe_dump({**raw, "name": "fresh"}))
    missing = tmp_path / "configs" / "missing.yaml"
    page = show(config, NOW, Monitor([bad, missing, fresh, config], []))
    assert "cannot be read (ValidationError)" in page and MARKER not in page
    assert "cannot be read (FileNotFoundError)" in page
    assert "there is no registry" in page
    assert "Nothing is running." in page
    assert not (tmp_path / "fresh" / "runs").exists()


def test_a_locked_registry_shows_the_last_answer(ctx, config, monkeypatch):
    monitor = Monitor([config], [])
    decide(ctx.registry, "smoke-a", BASE, False)
    lock = sqlite3.connect(ctx.config.db_path)
    connect = sqlite3.connect
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: connect(*a, **{**k, "timeout": 0}))
    lock.execute("BEGIN EXCLUSIVE")
    assert "The registry is busy right now." in show(config, NOW, monitor)
    lock.rollback()
    assert "busy" not in show(config, NOW, monitor)
    lock.execute("BEGIN EXCLUSIVE")
    page = show(config, NOW, monitor)
    assert "a moment ago" in page and "smoke-a" in page
    lock.close()


def test_a_file_that_is_not_a_registry(ctx, config):
    ctx.config.db_path.write_text("not a database, " * 100)
    assert "The registry cannot be read (DatabaseError)." in show(config)


def test_a_damaged_row_is_that_models_problem(ctx, config):
    decide(ctx.registry, "smoke-a", BASE, True, {"delta": 0.1, "interval": ["x", MARKER]})
    page = show(config)
    assert "This model cannot be shown (ValueError)." in page and MARKER not in page


# read only, local only


def test_the_registry_is_opened_read_only(ctx, config, monkeypatch):
    stage(ctx.registry, "collect", NOW - 9, NOW - 8, "succeeded")
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        ReadOnlyRegistry(ctx.config.db_path).execute("DELETE FROM stage_runs")
    before = ctx.config.db_path.read_bytes()
    monkeypatch.setattr(Registry, "__init__", lambda *a: pytest.fail("the constructor writes"))
    assert "Collect" in show(config)
    assert ctx.config.db_path.read_bytes() == before


@pytest.fixture
def serve():
    servers = []

    def start(*configs):
        server = Server(0, Monitor(list(configs), []), None)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return server

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def ask(server, method="GET", path="/", host_header=None):
    port = server.server_address[1]
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.putrequest(method, path, skip_host=True)
    if host_header != "":
        conn.putheader("Host", host_header or f"127.0.0.1:{port}")
    conn.endheaders()
    response = conn.getresponse()
    body = response.read().decode()
    conn.close()
    return response, body


def test_the_server_listens_on_loopback_only(config, serve):
    assert serve(config).server_address[0] == "127.0.0.1"


@pytest.mark.parametrize("method", ["POST", "PUT", "DELETE", "PATCH", "OPTIONS", "MADEUP"])
def test_every_other_method_is_refused(config, serve, method):
    response, _ = ask(serve(config), method)
    assert response.status == 405 and response.getheader("Allow") == "GET, HEAD"


def test_there_is_no_login_unless_asked_for(config, serve):
    server = serve(config)
    assert ask(server, "POST", "/login")[0].status == 405
    assert ask(server, path="/login")[0].status == ask(server, path="/jobs")[0].status == 404


def test_head_has_no_body(config, serve):
    port = serve(config).server_address[1]
    with socket.create_connection(("127.0.0.1", port), timeout=10) as conn:
        conn.sendall(f"HEAD / HTTP/1.0\r\nHost: localhost:{port}\r\n\r\n".encode())
        reply = b"".join(iter(lambda: conn.recv(65536), b"")).decode()
    assert " 200 " in reply.splitlines()[0] and reply.endswith("\r\n\r\n")
    assert "<" not in reply


def test_a_foreign_host_header_is_refused(config, serve):
    server = serve(config)
    port = server.server_address[1]
    for wrong in ("", "evil.example", f"evil.example:{port}", "127.0.0.1", "localhost:1"):
        for method in ("GET", "HEAD", "POST"):
            assert ask(server, method, host_header=wrong)[0].status == 403
    for path in ("/page.css", "/page.js"):
        assert ask(server, path=path, host_header="evil.example")[0].status == 403
    assert ask(server, host_header=f"localhost:{port}")[0].status == 200


def test_the_policy_allows_only_this_servers_files(config, serve):
    server = serve(config)
    for path, status in (("/", 200), ("/page.css", 200), ("/page.js", 200), ("/../cli.py", 404)):
        response, body = ask(server, path=path)
        assert response.status == status
        policy = response.getheader("Content-Security-Policy")
        assert policy.startswith("default-src 'none'") and "unsafe" not in policy
        assert "frame-ancestors 'none'" in policy and "form-action 'none'" in policy
        assert response.getheader("X-Content-Type-Options") == "nosniff"
        assert "//" not in re.sub(r"^//.*", "", body, flags=re.M)  # no outside address
        assert "style=" not in body and "<form" not in body and "<button" not in body


def test_everything_shown_is_escaped(ctx, config):
    nasty = "<script>alert(1)</script>"
    decide(ctx.registry, nasty, BASE, True, {"metric": nasty, "delta": 0.1})
    stage(ctx.registry, nasty, NOW - 9, NOW - 8, "succeeded")
    ctx.registry.set_champion("smoke", BASE)
    page = show(config)
    assert nasty not in page and "&lt;script&gt;alert(1)" in page


def test_one_read_serves_many_requests(config, serve, monkeypatch):
    server = serve(config)
    reads = []
    real = server.monitor.read
    monkeypatch.setattr(server.monitor, "read", lambda now: reads.append(now) or real(now))
    first = ask(server)[1]
    assert ask(server)[1] == first and len(reads) == 1


def test_no_content_reaches_any_response(ctx, config, training, serve, capfd):
    cfg = ctx.config
    row = request(MARKER, shadow=True)
    row["request"]["messages"].append({"role": "assistant", "content": MARKER})
    write_jsonl(cfg.runs_dir / "traffic" / "d.jsonl", [row, {"request": MARKER}])
    write_jsonl(cfg.data_dir / "datasets" / "labeled" / "h" / "rows.jsonl", [{"x": MARKER}])
    ctx.registry.add_dataset("smoke", "labeled", "h", cfg.data_dir / MARKER, 1)
    write_log(training, f"{MARKER}\n" + step(3) + MARKER, NOW)
    stage(ctx.registry, "label", NOW - 99, NOW - 98, "failed", {"error": f"KeyError('{MARKER}')"})
    stage(ctx.registry, "gate", NOW - 97, NOW - 96, "succeeded", {"report": MARKER})
    decide(ctx.registry, "smoke-a", BASE, True, {"delta": 0.1, "interval": [0, 1], "x": MARKER})
    server = serve(config)
    port = server.server_address[1]
    pages = [ask(server, path=p) for p in ("/", "/page.css", "/page.js", f"/{MARKER}")]
    pages += [ask(server, m) for m in ("POST", "HEAD")]
    pages.append(ask(server, host_header=f"{MARKER}:{port}"))
    assert "step 3 of 40" in text(pages[0][1]) and "KeyError" in pages[0][1]
    for response, body in pages:
        assert MARKER not in body and MARKER not in str(response.getheaders())

    def broken(now):
        raise RuntimeError(MARKER)

    server.monitor.read = broken
    server.read_at = float("-inf")
    with pytest.raises(http.client.RemoteDisconnected):
        ask(server)
    out = capfd.readouterr()
    assert MARKER not in out.out + out.err and "RuntimeError" in out.err


def test_the_command_reports_a_port_in_use(config, serve):
    port = serve(config).server_address[1]
    result = CliRunner().invoke(app, ["ui", "-c", str(config), "--port", str(port)])
    assert result.exit_code == 1 and "cannot listen" in result.stdout


def test_a_sink_elsewhere_is_not_counted_as_zero(make_config):
    cfg = make_config(**{"serve.log": {"enabled": False}})
    Registry(cfg.db_path)
    assert "not logged on this machine" in show(cfg.root / "configs" / "smoke.yaml")


def test_a_paused_model_says_why(ctx, config):
    details = {"run": None, "skipped": True, "paused_after": 3}
    stage(ctx.registry, "train", NOW - 60, NOW - 59, "succeeded", details)
    assert "Paused: the last 3 candidates were rejected" in text(show(config))
