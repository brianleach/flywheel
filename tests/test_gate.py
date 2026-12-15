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
            (ctx.task.label(r) or f"{ref} says") if ok else "no idea"
            for r, ok in zip(evals.rows, right, strict=True)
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


def test_gate_records_details_for_history(two_runs, monkeypatch):
    import json

    answers(monkeypatch, {BASE: False, "smoke-bbb": True})
    gate(two_runs)
    details = json.loads(two_runs.registry.decisions("smoke")[-1]["details"])
    assert details["rows"] == 4 and details["delta"] > 0 and details["traffic"] is None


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


def with_traffic(ctx, rows, min_rows=3):
    from flywheel.config import Judge, TrafficEval
    from flywheel.datasets import save_version

    held = [
        ctx.task.normalize({"messages": [{"role": "user", "content": f"Question {i}?"}]})
        for i in range(rows)
    ]
    digest, path, _ = save_version(ctx.config.data_dir, "traffic-eval", held, {})
    ctx.registry.add_dataset("smoke", "traffic-eval", digest, path, rows)
    ctx.config.traffic_eval = TrafficEval(
        fraction=0.1,
        size=50,
        min_rows=min_rows,
        judge=Judge(base_url="http://127.0.0.1:9/v1", model="j"),
    )
    return ctx


def prefer(monkeypatch, ref):
    """A fake judge that picks the answer from `ref`, or reports a tie."""
    asked = []

    def fake_judge_pair(client, question, first, second):
        asked.append((first, second))
        for i, answer in ((1, first), (2, second)):
            if ref and answer.startswith(ref):
                return i
        return 0

    monkeypatch.setattr(gate_module, "judge_pair", fake_judge_pair)
    return asked


def test_traffic_head_to_head_reports_and_passes(two_runs, monkeypatch):
    answers(monkeypatch, {BASE: False, "smoke-bbb": True})
    with_traffic(two_runs, rows=4)
    asked = prefer(monkeypatch, "smoke-bbb")
    result = gate(two_runs)
    assert result["action"] == "pending_approval"
    assert result["traffic"]["preferred"] == 1.0
    # both orders for every row
    assert len(asked) == 8 and asked[0] == tuple(reversed(asked[1]))


def test_a_significant_traffic_loss_rejects_a_usenet_gain(two_runs, monkeypatch):
    answers(monkeypatch, {BASE: False, "smoke-bbb": True})
    with_traffic(two_runs, rows=4)
    prefer(monkeypatch, "no idea")  # the champion's answers
    result = gate(two_runs)
    assert result["traffic"]["interval"][1] < 0
    assert result["action"] == "rejected"


def test_a_judge_that_always_picks_one_position_scores_ties(two_runs, monkeypatch):
    answers(monkeypatch, {BASE: False, "smoke-bbb": True})
    with_traffic(two_runs, rows=4)
    monkeypatch.setattr(gate_module, "judge_pair", lambda *a: 1)
    result = gate(two_runs)
    assert result["traffic"]["preferred"] == 0.5
    assert result["action"] == "pending_approval"


def test_a_small_traffic_set_is_skipped(two_runs, monkeypatch):
    answers(monkeypatch, {BASE: False, "smoke-bbb": True})
    with_traffic(two_runs, rows=2, min_rows=3)
    asked = prefer(monkeypatch, "base")
    result = gate(two_runs)
    assert result["traffic"] is None and asked == []
    assert result["action"] == "pending_approval"
    assert any("traffic eval skipped: 2 rows, needs 3" in line for line in two_runs.lines)


def test_traffic_judgments_are_cached_and_the_judge_unloaded(two_runs, monkeypatch):
    answers(monkeypatch, {BASE: False, "smoke-bbb": True})
    with_traffic(two_runs, rows=4)
    two_runs.config.traffic_eval.judge.unload_ollama = True
    asked = prefer(monkeypatch, "smoke-bbb")
    unloaded = []
    monkeypatch.setattr(gate_module, "unload_ollama", lambda client, model: unloaded.append(model))
    held = gate_module.load_traffic_eval(two_runs.config, two_runs.task, two_runs.registry)
    gate_module.compare_traffic(two_runs, "smoke-bbb", BASE, held)
    gate_module.compare_traffic(two_runs, "smoke-bbb", BASE, held)
    assert len(asked) == 8 and unloaded == ["j", "j"]


def test_traffic_judge_respects_local_only(make_config):
    from flywheel.policy import PolicyViolation

    with pytest.raises(PolicyViolation):
        make_config(
            traffic_eval={
                "fraction": 0.1,
                "size": 50,
                "judge": {"base_url": "https://api.example.com/v1", "model": "j"},
            }
        )


def reply_client(reply, seen=None):
    import json as _json

    import httpx

    from flywheel.openai_client import ChatClient

    def handle(request):
        if seen is not None:
            seen.append(_json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": reply}}]})

    return ChatClient(
        "http://127.0.0.1:9/v1", "j", "local-only", "judge",
        transport=httpx.MockTransport(handle), reasoning_effort="none",
    )  # fmt: skip


def test_a_judge_reply_without_a_verdict_is_an_error(two_runs):
    row = two_runs.task.normalize({"messages": [{"role": "user", "content": "Q?"}]})
    with pytest.raises(gate_module.JudgeError, match="reasoning_effort"):
        gate_module.judge_pair(reply_client(""), "Q?", "a", "b")
    with pytest.raises(gate_module.JudgeError):
        gate_module.judge_one(reply_client("<think>hmm</think>"), two_runs, row, "a")
    assert gate_module.judge_pair(reply_client("2"), "Q?", "a", "b") == 2
    assert gate_module.judge_one(reply_client("10"), two_runs, row, "a") == 1.0


def test_reasoning_effort_is_sent_with_each_request():
    seen = []
    gate_module.judge_pair(reply_client("1", seen), "Q?", "a", "b")
    assert seen[0]["reasoning_effort"] == "none"


def test_judge_scores_respect_local_only(two_runs, monkeypatch):
    from flywheel.config import Judge
    from flywheel.policy import PolicyViolation

    answers(monkeypatch, {BASE: False, "smoke-bbb": True})
    two_runs.config.eval.metric = "judge"
    two_runs.config.eval.judge = Judge(base_url="https://api.example.com/v1", model="j")
    with pytest.raises(PolicyViolation):
        gate(two_runs)


SCORER = """
import json, sys
payload = json.load(sys.stdin)
with open(sys.argv[1], "a") as f:
    f.write(json.dumps(payload) + "\\n")
print("scoring")
print("0.0" if payload["answer"] == "no idea" else "1.0")
"""


def scorer(tmp_path, script=SCORER):
    import sys

    seen = tmp_path / "seen.jsonl"
    return [sys.executable, "-c", script, str(seen)], seen


def seen_rows(seen):
    import json

    return [json.loads(line) for line in seen.read_text().splitlines()] if seen.exists() else []


def test_command_scores_answers_from_stdin_and_caches_them(two_runs, monkeypatch, tmp_path):
    answers(monkeypatch, {BASE: False, "smoke-bbb": True})
    two_runs.config.eval.metric = "command"
    two_runs.config.eval.command, seen = scorer(tmp_path)
    assert gate(two_runs)["action"] == "pending_approval"
    payloads = seen_rows(seen)
    assert len(payloads) == 8
    evals = gate_module.load_eval(two_runs.config, two_runs.task)
    first = evals.rows[0]
    assert {"key": two_runs.task.key(first), "row": first, "answer": "no idea"} in payloads
    gate_module.row_scores(two_runs, "smoke-bbb", evals)
    assert len(seen_rows(seen)) == 8


def test_a_changed_command_rescores(two_runs, monkeypatch, tmp_path):
    answers(monkeypatch, {"smoke-bbb": True})
    two_runs.config.eval.metric = "command"
    two_runs.config.eval.command, seen = scorer(tmp_path)
    evals = gate_module.load_eval(two_runs.config, two_runs.task)
    gate_module.row_scores(two_runs, "smoke-bbb", evals)
    two_runs.config.eval.command = [*two_runs.config.eval.command, "changed"]
    _, scores = gate_module.row_scores(two_runs, "smoke-bbb", evals)
    assert len(seen_rows(seen)) == 8 and scores == [1.0] * 4


def test_the_command_runs_from_the_config_root(two_runs, monkeypatch, tmp_path):
    import sys

    answers(monkeypatch, {"smoke-bbb": True})
    (two_runs.config.root / "score.py").write_text("print(1)\n")
    two_runs.config.eval.metric = "command"
    two_runs.config.eval.command = [sys.executable, "score.py"]
    evals = gate_module.load_eval(two_runs.config, two_runs.task)
    assert gate_module.row_scores(two_runs, "smoke-bbb", evals)[1] == [1.0] * 4


@pytest.mark.parametrize(
    "script, reason, timeout",
    [
        ("import sys; sys.stderr.write('boom\\n'); sys.exit(3)", "exit status 3", 60),
        ("print(1.5)", "not a score", 60),
        ("print(-0.1)", "not a score", 60),
        ("print('pass')", "not a score", 60),
        ("pass", "not a score", 60),
        ("import time; time.sleep(5)", "timed out", 0.5),
    ],
)
def test_a_broken_scorer_is_an_error_not_a_zero(two_runs, monkeypatch, script, reason, timeout):
    import sys

    answers(monkeypatch, {"smoke-bbb": True})
    two_runs.config.eval.metric = "command"
    two_runs.config.eval.command = [sys.executable, "-c", script]
    two_runs.config.eval.command_timeout_s = timeout
    evals = gate_module.load_eval(two_runs.config, two_runs.task)
    with pytest.raises(gate_module.CommandError, match=reason) as err:
        gate_module.row_scores(two_runs, "smoke-bbb", evals)
    assert two_runs.task.key(evals.rows[0]) in str(err.value)
    if "boom" in script:
        assert "boom" in str(err.value)


def test_command_metric_takes_eval_rows_without_a_reference(two_runs, tmp_path):
    import json

    path = tmp_path / "unlabeled.jsonl"
    path.write_text(json.dumps({"prompt": "write a test"}) + "\n")
    two_runs.config.eval.path = path
    with pytest.raises(ValueError, match="reference answer"):
        gate_module.load_eval(two_runs.config, two_runs.task)
    two_runs.config.eval.metric = "command"
    assert len(gate_module.load_eval(two_runs.config, two_runs.task).rows) == 1
