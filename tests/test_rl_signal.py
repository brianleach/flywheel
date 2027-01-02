import json
from itertools import cycle

import pytest
from conftest import write_jsonl
from typer.testing import CliRunner

from flywheel import rl_signal
from flywheel.cli import app
from flywheel.datasets import read_jsonl
from flywheel.registry import BASE
from flywheel.rl_signal import REASON, Group, Sampling, SignalCheck, check_signal, choose_rows
from flywheel.stages import Context
from flywheel.stages import gate as gate_module
from flywheel.stages.collect import collect
from flywheel.stages.label import label

CONFIG = {
    "sources": [{"type": "file", "path": "train.jsonl"}],
    "eval.path": "eval.jsonl",
    "eval.metric": "exact",
}


def row(question, answer, kind):
    messages = [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
    return {"messages": messages, "kind": kind}


@pytest.fixture
def make_ctx(make_config, tmp_path):
    """Twelve good rows and four bad ones, collected and labeled."""

    def make(**overrides):
        rows = [row(f"good {i}", "merge", "good") for i in range(12)]
        rows += [row(f"bad {i}", "review", "bad") for i in range(4)]
        write_jsonl(tmp_path / "train.jsonl", rows)
        write_jsonl(tmp_path / "eval.jsonl", [row("held out", "merge", "good")])
        ctx = Context.from_config(make_config(**CONFIG | overrides), log=lambda _: None)
        collect(ctx)
        label(ctx)
        return ctx

    return make


@pytest.fixture
def model(monkeypatch):
    """A model that gives these answers in turn, whatever it is asked."""

    def make(*answers):
        asked = []
        turn = cycle(answers)

        class Server:
            url = "http://127.0.0.1:1"

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        class Client:
            def __init__(self, *args, **kwargs):
                pass

            def complete(self, messages, max_tokens, temperature):
                asked.append((messages, max_tokens, temperature))
                return next(turn)

        monkeypatch.setattr(rl_signal, "server_for", lambda ctx, ref, folder: Server())
        monkeypatch.setattr(rl_signal, "ChatClient", Client)
        return asked

    return make


def group(kind, *scores, answers=()):
    return Group(kind, "merge", list(answers) or ["merge"] * len(scores), list(scores))


# what counts as signal


def test_rows_whose_answers_differ_in_score_are_signal():
    check = SignalCheck(BASE, Sampling(), [group("a", 0, 1), group("a", 1, 0, 1)])
    assert check.problems(0.5) == []


def test_too_many_flat_rows_are_reported():
    groups = [group("a", 1, 1), group("a", 1, 1), group("a", 0, 1)]
    (problem,) = SignalCheck(BASE, Sampling(), groups).problems(0.5)
    assert "67% of rows" in problem
    assert SignalCheck(BASE, Sampling(), groups).problems(0.7) == []


def test_a_kind_that_is_never_right_is_reported_even_when_the_rest_is_fine():
    groups = [group("good", 0, 1), group("good", 1, 0), group("swapped", 0, 0)]
    (problem,) = SignalCheck(BASE, Sampling(), groups).problems(0.5)
    assert "no answer to any swapped row" in problem


def test_a_model_that_always_says_merge_fails(make_ctx, model):
    model("merge")
    check = check_signal(make_ctx(), BASE, Sampling(groups=8, samples=4, by="kind"))
    assert len(check.problems(0.5)) == 2
    text = check.render()
    assert "answers given: merge 100%" in text
    good, bad = (next(x for x in text.splitlines() if x.startswith(k)) for k in ("good", "bad"))
    assert good.split() == ["good", "4", "1.000", "100%", "0%"]
    assert bad.split() == ["bad", "4", "0.000", "100%", "100%"]


def test_answers_are_counted_the_way_the_metric_reads_them():
    groups = [group("a", 1, 1, 0, answers=["Merge.", "merge", "I think so"])]
    assert "merge 67%, anything else 33%" in SignalCheck(BASE, Sampling(), groups).render()


# which rows are asked


def test_kinds_are_sampled_in_turn_so_a_rare_one_is_not_missed(make_ctx):
    _, rows = choose_rows(make_ctx(), Sampling(groups=6, by="kind"))
    kinds = [r["meta"]["kind"] for r in rows]
    assert kinds.count("good") == kinds.count("bad") == 3


def test_every_row_is_used_when_more_are_asked_for(make_ctx):
    _, rows = choose_rows(make_ctx(), Sampling(groups=99, by="kind"))
    assert len(rows) == 16


def test_held_out_rows_are_never_asked(make_ctx, tmp_path):
    ctx = make_ctx()
    # Held out after the dataset was built, so collect could not drop it.
    write_jsonl(tmp_path / "eval.jsonl", [row("bad 0", "review", "bad")])
    _, rows = choose_rows(ctx, Sampling(groups=99))
    questions = [r["messages"][0]["content"] for r in rows]
    assert len(questions) == 15 and "bad 0" not in questions


def test_an_unknown_field_is_refused(make_ctx):
    with pytest.raises(ValueError, match="no training row has a field named 'knid'"):
        choose_rows(make_ctx(), Sampling(by="knid"))


def test_it_needs_a_labeled_dataset(make_config):
    ctx = Context.from_config(make_config())
    with pytest.raises(RuntimeError, match="collect and --stage label"):
        choose_rows(ctx, Sampling())


# sampling


def test_each_row_is_asked_several_times_at_the_given_temperature(make_ctx, model):
    asked = model("merge", "review")
    ctx = make_ctx()
    check_signal(ctx, BASE, Sampling(groups=3, samples=4, temperature=0.7))
    assert len(asked) == 12
    assert {t for _, _, t in asked} == {0.7}
    assert all(m[-1]["role"] == "user" for m, _, _ in asked)  # the answer is not given away


def test_a_stopped_check_resumes_and_other_settings_ask_again(make_ctx, model):
    asked = model("merge", "review")
    ctx = make_ctx()
    check_signal(ctx, BASE, Sampling(groups=3, samples=2))
    check_signal(ctx, BASE, Sampling(groups=5, samples=2))
    assert len(asked) == 10  # the first three rows came from the cache
    check_signal(ctx, BASE, Sampling(groups=5, samples=2, temperature=0.5))
    assert len(asked) == 20
    assert len(list((ctx.config.runs_dir / "signal").glob("*.jsonl"))) == 2


def test_with_a_reason_only_the_last_line_is_scored(make_ctx, model):
    asked = model("I would not merge.\n\nreview\n", "It fits, review would agree.\nmerge")
    ctx = make_ctx()
    check = check_signal(ctx, BASE, Sampling(groups=4, samples=2, reason=True, by="kind"))
    assert all(sorted(g.answers) == ["merge", "review"] for g in check.groups)
    assert check.problems(0.5) == []
    messages, max_tokens, _ = asked[0]
    assert messages[-1]["content"].endswith(REASON)
    assert max_tokens > ctx.config.eval.max_tokens
    # The whole answers are kept, to read later.
    (path,) = (ctx.config.runs_dir / "signal").glob("*.jsonl")
    assert "I would not merge" in json.dumps(list(read_jsonl(path)))


@pytest.mark.parametrize(
    "last_line",
    [
        "Answer: review",
        "**Answer:** review.",
        "Reply `review`.",
        "The reply is review",
        "My answer: review",
        "It leaves a file out. Answer: review",
    ],
)
def test_a_lead_in_to_the_answer_is_not_scored(make_ctx, model, last_line):
    model(f"It leaves a file out.\n\n{last_line}")
    check = check_signal(make_ctx(), BASE, Sampling(groups=2, samples=2, reason=True, by="kind"))
    assert [g.scores for g in check.kinds()["bad"]] == [[1.0, 1.0]]


def test_repeating_the_instructions_is_not_an_answer(make_ctx, model):
    model("Reply `review` if part of the change is missing.")
    check = check_signal(make_ctx(), BASE, Sampling(groups=2, samples=2, reason=True))
    assert all(g.scores == [0.0, 0.0] for g in check.groups)


def test_another_base_model_is_asked_again(make_ctx, model):
    asked = model("merge", "review")
    ctx = make_ctx()
    check_signal(ctx, BASE, Sampling(groups=3, samples=2))
    ctx.config.base_model = "example/larger"
    check_signal(ctx, BASE, Sampling(groups=3, samples=2))
    assert len(asked) == 12


def test_an_empty_answer_scores_zero(make_ctx, model):
    model("")
    check = check_signal(make_ctx(), BASE, Sampling(groups=2, samples=2, reason=True))
    assert all(g.scores == [0.0, 0.0] for g in check.groups)


# scoring


def test_a_command_scores_each_different_answer_once(make_ctx, model, monkeypatch):
    model("merge", "merge", "review")
    ctx = make_ctx(**{"eval.metric": "command", "eval.command": ["true"]})
    runs = []

    def fake(ctx, key, row, answer):
        runs.append(answer)
        return 0.25 if answer == "merge" else 0.75

    monkeypatch.setattr(rl_signal, "command_one", fake)
    check = check_signal(ctx, BASE, Sampling(groups=1, samples=3))
    assert check.groups[0].scores == [0.25, 0.25, 0.75]
    assert sorted(runs) == ["merge", "review"]


def test_a_judge_is_refused_before_a_model_starts(make_ctx, monkeypatch):
    judge = {"base_url": "http://127.0.0.1:1/v1", "model": "j"}
    ctx = make_ctx(**{"eval.metric": "judge", "eval.judge": judge})
    monkeypatch.setattr(rl_signal, "server_for", lambda *a: pytest.fail("started a model"))
    with pytest.raises(ValueError, match="not with a judge"):
        check_signal(ctx, BASE, Sampling())


def test_it_will_not_start_beside_a_running_server(make_ctx, monkeypatch):
    monkeypatch.setattr(gate_module.preflight, "running_servers", lambda runs: ["serve.pid"])
    with pytest.raises(RuntimeError, match="stop the running model server first"):
        check_signal(make_ctx(), BASE, Sampling())


# the command


@pytest.mark.parametrize(("answers", "code"), [(("merge", "review"), 0), (("merge",), 1)])
def test_rl_signal_exits_by_what_it_found(make_ctx, model, answers, code):
    path = make_ctx().config.root / "configs" / "smoke.yaml"
    model(*answers)
    args = ["rl-signal", "-c", str(path), "--groups", "4", "--samples", "2", "--by", "kind"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == code, result.output
    assert "base: 4 training rows, 2 answers each" in result.stdout
    assert ("FIX" in result.stdout) == bool(code)
