import pytest

from flywheel.tasks import get_task
from flywheel.tasks.lora_llm import token_f1

task = get_task("lora-llm")
SYS = {"role": "system", "content": "s"}


def test_normalize_formats():
    row = task.normalize({"prompt": "q", "completion": "a", "id": 3})
    assert row == {
        "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
        "meta": {"id": 3},
    }
    assert not task.is_labeled(task.normalize({"prompt": "q"}))
    assert task.normalize({"text": "free text"}) is None
    assert task.normalize({"messages": [{"role": "tool", "content": "x"}]}) is None
    assert task.normalize({"messages": [SYS]}) is None


def test_key_ignores_the_answer():
    a = task.normalize({"messages": [SYS, {"role": "user", "content": "q"}]})
    b = task.with_label(a, "an answer", "rules")
    assert task.key(a) == task.key(b)
    assert task.is_labeled(b) and task.label(b) == "an answer"
    assert b["meta"]["labeler"] == "rules"


def test_from_traffic_keeps_prompt_and_served_answer_as_meta():
    record = {
        "ts": 1.0,
        "request": {"messages": [{"role": "user", "content": "q"}]},
        "response": {"choices": [{"message": {"role": "assistant", "content": "served"}}]},
    }
    row = task.from_traffic(record)
    assert not task.is_labeled(row)
    assert row["meta"]["served"] == "served"


def test_a_shadow_copy_keeps_the_sites_answer_as_the_label():
    messages = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "site answer"}]
    record = {"ts": 1.0, "shadow": True, "request": {"messages": messages}, "response": {}}
    row = task.from_traffic(record)
    assert task.label(row) == "site answer"
    assert row["meta"]["labeler"] == "site"
    assert not task.is_labeled(task.from_traffic({**record, "shadow": False}))


@pytest.mark.parametrize(
    ("metric", "pred", "ref", "expected"),
    [
        ("exact", "Snow is white.", "snow is WHITE", 1.0),
        ("contains", "I think snow is white, yes", "snow is white", 1.0),
        ("contains", "no", "snow is white", 0.0),
    ],
)
def test_scores(metric, pred, ref, expected):
    assert task.score(pred, ref, metric) == expected


def test_token_f1():
    assert token_f1("snow is white", "snow is white") == 1.0
    assert 0 < token_f1("snow is very white", "snow is white") < 1
    assert token_f1("", "x") == 0.0


def test_training_example_carries_sample_weight():
    row = task.normalize(
        {
            "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
            "weight": 5.0,
        }
    )
    assert task.training_example(row) == {
        "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
        "weight": 5.0,
    }
    plain = task.normalize(
        {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}
    )
    assert task.training_example(plain) == {
        "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    }
