import httpx

from flywheel.config import TeacherLabeler
from flywheel.openai_client import ChatClient
from flywheel.stages.collect import collect
from flywheel.stages.label import label

LOCAL = "http://127.0.0.1:11434/v1"


def teacher_returning(payload: dict) -> ChatClient:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    return ChatClient(
        LOCAL, "teacher", "local-only", "teacher", transport=httpx.MockTransport(handler)
    )


def test_malformed_teacher_reply_is_logged_and_counted(ctx):
    ctx.config.labeler.rules.responses = []
    ctx.config.labeler.teacher = TeacherLabeler(base_url=LOCAL, model="teacher")
    collect(ctx)
    result = label(ctx, client=teacher_returning({"choices": []}))
    assert result["counts"]["teacher_failed"] == 1
    assert "labeled_by_teacher" not in result["counts"]
    # 13 labeled rows came from the source; the one unlabeled row failed
    assert result["rows"] == 13
    assert [line for line in ctx.lines if "teacher failed" in line] != []


def test_empty_teacher_answer_is_counted(ctx):
    ctx.config.labeler.rules.responses = []
    ctx.config.labeler.teacher = TeacherLabeler(base_url=LOCAL, model="teacher")
    collect(ctx)
    result = label(ctx, client=teacher_returning({"choices": [{"message": {"content": ""}}]}))
    assert result["counts"]["teacher_empty"] == 1
    assert "labeled_by_teacher" not in result["counts"]
    assert result["rows"] == 13
