import importlib.util
from pathlib import Path

from flywheel.config import load_config

ROOT = Path(__file__).parent.parent


def load_prepare():
    spec = importlib.util.spec_from_file_location("prepare", ROOT / "examples/dolly/prepare.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_example_split_keeps_sets_apart_and_questions_unlabeled():
    prepare = load_prepare()
    records = [
        {"instruction": f"Q{i}?", "context": f"Passage {i}.", "response": f"A{i}.", "category": c}
        for i in range(800)
        for c in ["closed_qa", "open_qa"]
    ]
    out = prepare.split(records)
    assert len(out["train"]) == 600 and len(out["eval"]) == 100 and len(out["questions"]) == 100
    users = {k: {r["messages"][1]["content"] for r in rows} for k, rows in out.items()}
    assert not users["train"] & users["eval"] and not users["eval"] & users["questions"]
    assert all(r["messages"][-1]["role"] == "user" for r in out["questions"])
    assert all(r["messages"][-1]["role"] == "assistant" for r in out["train"])


def test_example_config_loads():
    cfg = load_config(ROOT / "configs/example.yaml")
    assert cfg.traffic_eval.judge.model != cfg.labeler.teacher.model
    assert cfg.traffic_eval.judge.reasoning_effort == "none"
