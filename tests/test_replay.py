import json

import httpx
import pytest
from conftest import write_jsonl

from flywheel.openai_client import ChatClient
from flywheel.policy import PolicyViolation
from flywheel.replay import replay
from flywheel.sources import traffic_dir


def questions(tmp_path, texts):
    return write_jsonl(
        tmp_path / "questions.jsonl",
        [{"messages": [{"role": "user", "content": t}]} for t in texts],
    )


def recording_client(sent):
    def handle(request):
        body = json.loads(request.content)
        sent.append(body["messages"][-1]["content"])
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    return ChatClient(
        "http://127.0.0.1:8190/v1", "smoke", "local-only", "replay",
        transport=httpx.MockTransport(handle),
    )  # fmt: skip


def test_replay_sends_the_next_unlogged_questions(ctx, tmp_path):
    write_jsonl(
        traffic_dir(ctx.config) / "2026-12-05.jsonl",
        [{"request": {"messages": [{"role": "user", "content": "A?"}]}, "response": {}}],
    )
    sent = []
    path = questions(tmp_path, ["A?", "B?", "C?", "D?"])
    assert replay(ctx, path, 2, recording_client(sent)) == 2
    assert sent == ["B?", "C?"]


def test_replay_drops_the_answer_from_labeled_rows(ctx, tmp_path):
    path = write_jsonl(
        tmp_path / "q.jsonl",
        [{"messages": [{"role": "user", "content": "A?"}, {"role": "assistant", "content": "x"}]}],
    )
    sent = []
    replay(ctx, path, 1, recording_client(sent))
    assert sent == ["A?"]


def test_replay_respects_local_only(ctx, tmp_path):
    ctx.config.serve.host = "10.0.0.5"
    with pytest.raises(PolicyViolation):
        replay(ctx, questions(tmp_path, ["A?"]), 1)
