import json
from types import SimpleNamespace

import pytest

from flywheel.datasets import read_jsonl
from flywheel.registry import BASE
from flywheel.stages import gate as gate_module


def test_generate_refuses_while_a_model_server_is_running(ctx, monkeypatch):
    evals = gate_module.load_eval(ctx.config, ctx.task)

    def refuse(*args):
        raise AssertionError("no model server should start")

    monkeypatch.setattr(gate_module, "get_backend", lambda cfg: "backend")
    monkeypatch.setattr(gate_module, "ModelServer", refuse)
    monkeypatch.setattr(gate_module.preflight, "running_servers", lambda runs: ["smoke-aaa"])
    with pytest.raises(RuntimeError, match=r"stop the running model server first \(smoke-aaa\)"):
        gate_module.generate(ctx, BASE, evals)


def test_generate_resumes_and_only_answers_the_missing_rows(ctx, monkeypatch):
    evals = gate_module.load_eval(ctx.config, ctx.task)
    keys = [ctx.task.key(r) for r in evals.rows]
    path = gate_module.answers_path(ctx, BASE, evals)
    path.parent.mkdir(parents=True, exist_ok=True)
    cached = [json.dumps({"key": k, "answer": f"cached {i}"}) for i, k in enumerate(keys[:-1])]
    path.write_text("\n".join(cached) + "\n")
    ctx.config.serve.backend_port = None
    started = []

    class FakeServer:
        def __init__(self, backend, adapter, host, port, ref, log, timeout_s):
            started.append((host, port, ref))
            self.url = "http://127.0.0.1:1"

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(gate_module, "get_backend", lambda cfg: SimpleNamespace(gpu_pids=list))
    monkeypatch.setattr(gate_module, "ModelServer", FakeServer)
    monkeypatch.setattr(
        gate_module,
        "ChatClient",
        lambda *a, **k: SimpleNamespace(complete=lambda messages, max_tokens: "fresh"),
    )

    answers = gate_module.generate(ctx, BASE, evals)

    written = list(read_jsonl(path))
    assert answers == ["cached 0", "cached 1", "cached 2", "fresh"]
    assert started == [("127.0.0.1", ctx.config.serve.port + 1, BASE)]
    assert [r["key"] for r in written] == keys
    assert written[-1]["answer"] == "fresh"


def test_generate_starts_no_server_when_every_answer_is_cached(ctx, monkeypatch):
    evals = gate_module.load_eval(ctx.config, ctx.task)
    keys = [ctx.task.key(r) for r in evals.rows]
    path = gate_module.answers_path(ctx, BASE, evals)
    path.parent.mkdir(parents=True, exist_ok=True)
    cached = [json.dumps({"key": k, "answer": f"cached {i}"}) for i, k in enumerate(keys)]
    path.write_text("\n".join(cached) + "\n")

    def refuse(cfg):
        raise AssertionError("no backend should be needed")

    monkeypatch.setattr(gate_module, "get_backend", refuse)

    answers = gate_module.generate(ctx, BASE, evals)
    assert answers == ["cached 0", "cached 1", "cached 2", "cached 3"]


def test_gate_refuses_when_there_is_no_finished_run(ctx, monkeypatch):
    monkeypatch.setattr(ctx.registry, "latest_run", lambda name: None)
    with pytest.raises(RuntimeError, match="no finished training run to gate"):
        gate_module.gate(ctx)


def test_gate_is_a_no_op_when_the_run_is_already_the_champion(ctx, monkeypatch):
    monkeypatch.setattr(ctx.registry, "champion", lambda name: "run-a")
    monkeypatch.setattr(ctx.registry, "latest_run", lambda name: {"id": "run-a"})
    result = gate_module.gate(ctx)
    assert result["run"] == "run-a"
    assert result["action"] == "is_champion"
    assert any("run-a is already the champion" in line for line in ctx.lines)
