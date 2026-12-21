import json
import time
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from flywheel import pipeline
from flywheel.activity import traffic_recent
from flywheel.cli import app
from flywheel.sources import traffic_dir

runner = CliRunner()


def make_ctx(name: str, port: int = 8100):
    return SimpleNamespace(config=SimpleNamespace(name=name, serve=SimpleNamespace(port=port)))


def test_traffic_recent_ignores_probes_and_old_records(ctx):
    path = traffic_dir(ctx.config) / "2026-12-21.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    now = time.time()
    path.write_text(json.dumps({"ts": now, "probe": True}) + "\n")
    assert not traffic_recent([ctx.config], 900, now=now)
    path.write_text(json.dumps({"ts": now - 3600, "probe": False}) + "\n")
    assert not traffic_recent([ctx.config], 900, now=now)
    path.write_text(json.dumps({"ts": now, "probe": False, "shadow": True}) + "\n")
    assert traffic_recent([ctx.config], 900, now=now)


def test_drain_skips_when_traffic_is_recent(monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline, "traffic_recent", lambda configs, seconds, now: True)
    monkeypatch.setattr(pipeline, "collect", lambda ctx: calls.append("collect"))
    lines = []
    failed = pipeline.drain([make_ctx("a")], 900, log=lines.append)
    assert failed == []
    assert calls == []
    assert "skipping" in lines[0]


def test_drain_pauses_at_stage_boundary_when_traffic_returns(monkeypatch):
    calls = []
    answers = iter([False, False, True])
    monkeypatch.setattr(pipeline, "traffic_recent", lambda configs, seconds, now: next(answers))
    monkeypatch.setattr(pipeline, "collect", lambda ctx: calls.append("collect"))
    monkeypatch.setattr(pipeline, "label", lambda ctx: calls.append("label"))
    monkeypatch.setattr(pipeline, "train", lambda ctx: calls.append("train"))
    monkeypatch.setattr(pipeline, "gate", lambda ctx: calls.append("gate"))
    lines = []
    failed = pipeline.drain([make_ctx("a")], 900, log=lines.append)
    assert failed == []
    assert calls == ["collect"]
    assert "pausing before a label" in lines[-1]


def test_drain_runs_stages_in_order_and_continues_after_a_failure(monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline, "traffic_recent", lambda configs, seconds, now: False)
    monkeypatch.setattr(
        pipeline,
        "collect",
        lambda ctx: calls.append(("collect", ctx.config.name)),
    )
    monkeypatch.setattr(pipeline, "label", lambda ctx: calls.append(("label", ctx.config.name)))
    monkeypatch.setattr(pipeline, "train", lambda ctx: calls.append(("train", ctx.config.name)))
    monkeypatch.setattr(pipeline, "gate", lambda ctx: calls.append(("gate", ctx.config.name)))
    lines = []
    failed = pipeline.drain([make_ctx("a"), make_ctx("b", 8101)], 900, log=lines.append)
    assert failed == []
    assert calls == [
        ("collect", "a"),
        ("label", "a"),
        ("train", "a"),
        ("gate", "a"),
        ("collect", "b"),
        ("label", "b"),
        ("train", "b"),
        ("gate", "b"),
    ]


def test_drain_reports_a_failing_config_and_runs_the_next(monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline, "traffic_recent", lambda configs, seconds, now: False)

    def collect(ctx):
        calls.append(("collect", ctx.config.name))
        if ctx.config.name == "a":
            raise RuntimeError("boom")

    monkeypatch.setattr(pipeline, "collect", collect)
    monkeypatch.setattr(pipeline, "label", lambda ctx: calls.append(("label", ctx.config.name)))
    monkeypatch.setattr(pipeline, "train", lambda ctx: calls.append(("train", ctx.config.name)))
    monkeypatch.setattr(pipeline, "gate", lambda ctx: calls.append(("gate", ctx.config.name)))
    lines = []
    failed = pipeline.drain([make_ctx("a"), make_ctx("b", 8101)], 900, log=lines.append)
    assert failed == ["a"]
    assert calls[0] == ("collect", "a")
    assert calls[1:] == [
        ("collect", "b"),
        ("label", "b"),
        ("train", "b"),
        ("gate", "b"),
    ]
    assert any("a failed" in line for line in lines)


@pytest.mark.parametrize(
    ("record", "exit_code"),
    [
        ({"ts": time.time(), "probe": True}, 0),
        ({"ts": time.time(), "probe": False}, 1),
    ],
)
def test_drain_check_exit_code(make_config, record, exit_code):
    cfg = make_config()
    path = cfg.root / "configs" / "smoke.yaml"
    traffic = traffic_dir(cfg)
    traffic.mkdir(parents=True, exist_ok=True)
    (traffic / "2026-12-21.jsonl").write_text(json.dumps(record) + "\n")
    result = runner.invoke(app, ["drain", "--check", "-c", str(path)])
    assert result.exit_code == exit_code, result.stdout
