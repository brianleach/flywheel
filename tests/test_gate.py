import pytest
from typer.testing import CliRunner

from flywheel.cli import app
from flywheel.registry import BASE
from flywheel.stages import gate as gate_module
from flywheel.stages.gate import gate, promote


@pytest.fixture
def two_runs(ctx):
    for rid in ("smoke-aaa", "smoke-bbb"):
        ctx.registry.upsert_run(rid, "smoke", "d", "torch", "running", "/x", {})
        ctx.registry.finish_run(rid, "succeeded", {})
    return ctx


def answers(monkeypatch, by_ref):
    calls = []

    def fake_generate(ctx, ref, evals):
        calls.append(ref)
        good = [ctx.task.label(r) for r in evals.rows]
        return good if by_ref[ref] else ["no idea"] * len(good)

    monkeypatch.setattr(gate_module, "generate", fake_generate)
    return calls


def test_better_candidate_waits_for_approval(two_runs, monkeypatch):
    answers(monkeypatch, {BASE: False, "smoke-bbb": True})
    result = gate(two_runs)
    assert result["run"] == "smoke-bbb" and result["action"] == "pending_approval"
    assert two_runs.registry.champion("smoke") == BASE


def test_worse_candidate_is_rejected_and_cannot_be_promoted(two_runs, monkeypatch):
    answers(monkeypatch, {BASE: True, "smoke-bbb": False})
    assert gate(two_runs)["action"] == "rejected"
    with pytest.raises(PermissionError):
        promote(two_runs, "smoke-bbb", approve=True)
    assert two_runs.registry.champion("smoke") == BASE


def test_margin_is_required(two_runs, monkeypatch):
    answers(monkeypatch, {BASE: True, "smoke-bbb": True})
    assert gate(two_runs)["action"] == "rejected"


def test_promotion_needs_approval_and_records_everything(two_runs, monkeypatch):
    answers(monkeypatch, {BASE: False, "smoke-bbb": True})
    gate(two_runs)
    assert promote(two_runs, "smoke-bbb", approve=False) == "declined"
    assert two_runs.registry.champion("smoke") == BASE
    assert promote(two_runs, "smoke-bbb", approve=True) == "approved"
    assert two_runs.registry.champion("smoke") == "smoke-bbb"
    actions = [d["action"] for d in two_runs.registry.decisions("smoke")]
    assert actions == ["pending_approval", "declined", "approved"]


def test_scores_are_cached_and_gate_is_idempotent(two_runs, monkeypatch):
    calls = answers(monkeypatch, {BASE: False, "smoke-bbb": True})
    gate(two_runs)
    again = gate(two_runs)
    assert again["repeat"] and calls == [BASE, "smoke-bbb"]


def test_new_champion_must_be_beaten(two_runs, monkeypatch):
    answers(monkeypatch, {BASE: False, "smoke-aaa": True, "smoke-bbb": True})
    gate(two_runs, run="smoke-aaa")
    promote(two_runs, "smoke-aaa", approve=True)
    # an older pass against base does not carry over to the new champion
    assert gate(two_runs, run="smoke-bbb")["action"] == "rejected"


def test_cli_promote_requires_a_flag(two_runs, monkeypatch):
    answers(monkeypatch, {BASE: False, "smoke-bbb": True})
    gate(two_runs)
    config = two_runs.config.root / "configs" / "smoke.yaml"
    result = CliRunner().invoke(app, ["promote", "smoke-bbb", "--config", str(config)])
    assert result.exit_code == 1 and "pending_approval" in result.stdout
    ok = CliRunner().invoke(app, ["promote", "smoke-bbb", "--config", str(config), "--approve"])
    assert ok.exit_code == 0, ok.stdout
    assert two_runs.registry.champion("smoke") == "smoke-bbb"


def test_judge_scores_respect_local_only(two_runs, monkeypatch):
    from flywheel.config import Judge
    from flywheel.policy import PolicyViolation

    answers(monkeypatch, {BASE: False, "smoke-bbb": True})
    two_runs.config.eval.metric = "judge"
    two_runs.config.eval.judge = Judge(base_url="https://api.example.com/v1", model="j")
    with pytest.raises(PolicyViolation):
        gate(two_runs)
