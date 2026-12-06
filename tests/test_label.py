import json
from pathlib import Path

import httpx
import pytest

from flywheel.config import TeacherLabeler
from flywheel.datasets import load_version
from flywheel.openai_client import ChatClient
from flywheel.policy import PolicyViolation
from flywheel.stages.collect import collect
from flywheel.stages.label import label

LOCAL = "http://127.0.0.1:11434/v1"


def fake_teacher(calls: list):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        question = body["messages"][-1]["content"]
        content = f"<think>hmm</think>Teacher says: {question}"
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    return ChatClient(
        LOCAL, "teacher", "local-only", "teacher", transport=httpx.MockTransport(handler)
    )


def rows_of(ctx, kind="labeled"):
    return load_version(ctx.registry.latest_dataset("smoke", kind)["path"])


def test_rules_label_and_unlabeled_rows_wait(ctx):
    collect(ctx)
    result = label(ctx)
    # 13 labeled in the source + tomato answered by a rule
    assert result["rows"] == 14
    assert result["counts"]["labeled_by_rule"] == 1
    tomato = [r for r in rows_of(ctx) if "tomato" in ctx.task.input_text(r)][0]
    assert ctx.task.label(tomato) == "A ripe tomato is red."
    assert tomato["meta"]["labeler"] == "rules"


def test_drop_rules(ctx):
    ctx.config.labeler.rules.drop_if = ["(?i)banana"]
    ctx.config.labeler.rules.min_answer_chars = 16
    collect(ctx)
    counts = label(ctx)["counts"]
    assert counts["dropped_by_rule"] == 1
    # "Snow is white." and "Coal is black." and "Milk is white." are under 16 chars
    assert counts["dropped_short_answer"] == 3


def test_teacher_labels_resumes_from_cache_and_strips_thinking(ctx):
    ctx.config.labeler.rules.responses = []
    ctx.config.labeler.teacher = TeacherLabeler(base_url=LOCAL, model="teacher")
    collect(ctx)
    calls = []
    result = label(ctx, client=fake_teacher(calls))
    assert result["counts"]["labeled_by_teacher"] == 1 and len(calls) == 1
    tomato = [r for r in rows_of(ctx) if "tomato" in ctx.task.input_text(r)][0]
    assert ctx.task.label(tomato) == "Teacher says: What color is a tomato?"
    assert tomato["meta"]["labeler"] == "teacher:teacher"
    again = []
    label(ctx, client=fake_teacher(again))
    assert again == []


def test_teacher_limit_leaves_the_rest_waiting(ctx):
    ctx.config.labeler.rules.responses = []
    ctx.config.labeler.teacher = TeacherLabeler(base_url=LOCAL, model="teacher", limit=0)
    collect(ctx)
    calls = []
    result = label(ctx, client=fake_teacher(calls))
    assert calls == [] and result["counts"]["waiting"] == 1


def test_local_only_refuses_a_remote_teacher_even_past_config_validation(ctx):
    # Assignment skips the config validator, as code assembling a config would.
    ctx.config.labeler.rules.responses = []
    ctx.config.labeler.teacher = TeacherLabeler(base_url="https://api.openai.com/v1", model="x")
    collect(ctx)
    with pytest.raises(PolicyViolation):
        label(ctx)


def test_unreachable_teacher_fails_the_stage(ctx):
    ctx.config.labeler.rules.responses = []
    ctx.config.labeler.teacher = TeacherLabeler(base_url=LOCAL, model="t")
    collect(ctx)

    def refuse(request):
        raise httpx.ConnectError("refused")

    client = ChatClient(LOCAL, "t", "local-only", "teacher", transport=httpx.MockTransport(refuse))
    with pytest.raises(RuntimeError, match="not reachable"):
        label(ctx, client=client)


def test_spot_check_export(ctx):
    collect(ctx)
    result = label(ctx)
    text = Path(result["spot_check"]).read_text()
    assert text.count("- [ ] ok") == ctx.config.labeler.spot_check.sample


def test_label_needs_a_collected_dataset(ctx):
    with pytest.raises(RuntimeError, match="collect"):
        label(ctx)


def test_api_key_comes_from_the_environment(monkeypatch):
    monkeypatch.delenv("FLYWHEEL_TEST_KEY", raising=False)
    with pytest.raises(RuntimeError, match="FLYWHEEL_TEST_KEY"):
        ChatClient(LOCAL, "m", "local-only", "teacher", api_key_env="FLYWHEEL_TEST_KEY")
    monkeypatch.setenv("FLYWHEEL_TEST_KEY", "secret")
    client = ChatClient(LOCAL, "m", "local-only", "teacher", api_key_env="FLYWHEEL_TEST_KEY")
    assert client.http.headers["Authorization"] == "Bearer secret"


def test_teacher_unloads_from_ollama_when_asked(ctx):
    ctx.config.labeler.rules.responses = []
    ctx.config.labeler.teacher = TeacherLabeler(base_url=LOCAL, model="teacher", unload_ollama=True)
    collect(ctx)
    seen = []

    def handler(request):
        seen.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"choices": [{"message": {"content": "red"}}]})

    client = ChatClient(LOCAL, "teacher", "local-only", "t", transport=httpx.MockTransport(handler))
    label(ctx, client=client)
    assert seen[-1] == ("/api/generate", {"model": "teacher", "keep_alive": 0})
