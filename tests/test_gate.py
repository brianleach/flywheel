from pathlib import Path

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
    """by_ref maps a ref to True (every answer right), False (every answer
    wrong) or a list saying which rows it gets right."""
    calls = []

    def fake_generate(ctx, ref, evals):
        calls.append(ref)
        right = by_ref[ref]
        if isinstance(right, bool):
            right = [right] * len(evals.rows)
        return [
            ctx.task.label(r) if ok else "no idea" for r, ok in zip(evals.rows, right, strict=True)
        ]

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


def test_a_mean_gain_inside_the_noise_is_rejected(two_runs, monkeypatch):
    # One row better out of four: the mean clears the margin, but a resample
    # without that row shows no gain, so the interval's low end is zero.
    answers(monkeypatch, {BASE: [False, True, True, True], "smoke-bbb": True})
    result = gate(two_runs)
    assert result["delta"] > two_runs.config.gate.margin
    assert result["interval"][0] < two_runs.config.gate.margin
    assert result["action"] == "rejected"
    assert (result["wins"], result["ties"], result["losses"]) == (1, 3, 0)


def test_gate_writes_a_side_by_side_report_worst_rows_first(two_runs, monkeypatch):
    answers(
        monkeypatch, {BASE: [True, False, False, False], "smoke-bbb": [False, True, True, True]}
    )
    report = gate(two_runs)["report"]
    text = Path(report).read_text()
    assert "smoke-bbb vs base" in text and "1 better" not in text and "3 better" in text
    sections = text.split("\n## ")[1:]
    assert len(sections) == 4
    assert sections[0].split(":")[1].strip().startswith("-1.000")
    assert (
        "**Champion (base)**\n\nA" in sections[0]
        and "**Candidate (smoke-bbb)**\n\nno idea" in sections[0]
    )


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


def test_judge_scores_are_cached_per_row(two_runs, monkeypatch):
    from flywheel.config import Judge

    answers(monkeypatch, {BASE: False, "smoke-bbb": True})
    two_runs.config.eval.metric = "judge"
    two_runs.config.eval.judge = Judge(base_url="http://127.0.0.1:9/v1", model="j")
    judged = []

    def fake_judge_one(client, ctx, row, answer):
        judged.append(answer)
        return 0.0 if answer == "no idea" else 1.0

    monkeypatch.setattr(gate_module, "judge_one", fake_judge_one)
    assert gate(two_runs)["action"] == "pending_approval"
    assert len(judged) == 8
    evals = gate_module.load_eval(two_runs.config, two_runs.task)
    gate_module.row_scores(two_runs, "smoke-bbb", evals)
    assert len(judged) == 8


def test_cli_compare_records_no_decision(two_runs, monkeypatch):
    answers(monkeypatch, {BASE: False, "smoke-aaa": True})
    config = two_runs.config.root / "configs" / "smoke.yaml"
    result = CliRunner().invoke(app, ["compare", "smoke-aaa", "--config", str(config)])
    assert result.exit_code == 0, result.stdout
    assert "interval" in result.stdout and "smoke-aaa-vs-base" in result.stdout
    assert two_runs.registry.decisions("smoke") == []


def test_judge_scores_respect_local_only(two_runs, monkeypatch):
    from flywheel.config import Judge
    from flywheel.policy import PolicyViolation

    answers(monkeypatch, {BASE: False, "smoke-bbb": True})
    two_runs.config.eval.metric = "judge"
    two_runs.config.eval.judge = Judge(base_url="https://api.example.com/v1", model="j")
    with pytest.raises(PolicyViolation):
        gate(two_runs)
