import json
import os
from pathlib import Path

import pytest
import yaml

from flywheel import preflight
from flywheel.backends import Backend, BackendError, MlxBackend, TorchBackend
from flywheel.config import WarmStart
from flywheel.datasets import load_version, save_version, write_jsonl
from flywheel.stages import train as train_module
from flywheel.stages.collect import collect
from flywheel.stages.label import label
from flywheel.stages.train import EvalLeak, run_id, train


class FakeBackend:
    name = "fake"

    def __init__(self, fail=False, seconds=None):
        self.fail = fail
        self.seconds = seconds
        self.calls = []

    def gpu_pids(self):
        return []

    def steps(self, train_rows):
        return 100

    def train(self, run_dir, steps, init_adapter, log):
        self.calls.append({"steps": steps, "init": init_adapter})
        if self.fail:
            raise RuntimeError("boom")
        assert (run_dir / "data" / "train.jsonl").exists()
        (run_dir / "adapter").mkdir(parents=True)
        rows = (run_dir / "data" / "train.jsonl").read_text().splitlines()
        metrics = {"final_train_loss": 0.1, "train_rows": len(rows), "steps": steps}
        if self.seconds:
            metrics.update(seconds=self.seconds, steps_timed=steps)
        return metrics

    def adapter_path(self, run_dir):
        return run_dir / "adapter"


@pytest.fixture
def labeled(ctx, monkeypatch):
    monkeypatch.setattr(preflight, "ollama_loaded", lambda: [])
    monkeypatch.setattr(preflight, "power_profile", lambda: "balanced")
    collect(ctx)
    label(ctx)
    return ctx


def use(monkeypatch, backend):
    monkeypatch.setattr(train_module, "get_backend", lambda config: backend)
    return backend


def test_train_records_a_run_and_is_idempotent(labeled, monkeypatch):
    backend = use(monkeypatch, FakeBackend())
    first = train(labeled)
    run = labeled.registry.get_run(first["run"])
    assert run["status"] == "succeeded"
    assert json.loads(run["metrics"])["train_rows"] == 13
    assert json.loads(run["params"])["valid_rows"] == 1
    second = train(labeled)
    assert second["skipped"] and len(backend.calls) == 1


def test_failed_training_is_recorded(labeled, monkeypatch):
    use(monkeypatch, FakeBackend(fail=True))
    with pytest.raises(RuntimeError, match="boom"):
        train(labeled)
    run = labeled.registry.query("SELECT * FROM runs")[0]
    assert run["status"] == "failed"
    stage = labeled.registry.query("SELECT * FROM stage_runs WHERE stage='train'")[0]
    assert stage["status"] == "failed"


def test_train_refuses_eval_rows(labeled, monkeypatch):
    use(monkeypatch, FakeBackend())
    eval_row = json.loads(labeled.config.eval.path.read_text().splitlines()[0])
    leaked = [labeled.task.normalize(eval_row)]
    digest, path, _ = save_version(labeled.config.data_dir, "labeled", leaked, {})
    labeled.registry.add_dataset("smoke", "labeled", digest, path, 1)
    with pytest.raises(EvalLeak):
        train(labeled)


def test_train_refuses_held_out_traffic(labeled, monkeypatch):
    use(monkeypatch, FakeBackend())
    row = labeled.task.normalize({"messages": [{"role": "user", "content": "Is jade green?"}]})
    digest, path, _ = save_version(labeled.config.data_dir, "traffic-eval", [row], {})
    labeled.registry.add_dataset("smoke", "traffic-eval", digest, path, 1)
    leaked = [labeled.task.with_label(row, "Yes.", "test")]
    digest, path, _ = save_version(labeled.config.data_dir, "labeled", leaked, {})
    labeled.registry.add_dataset("smoke", "labeled", digest, path, 1)
    with pytest.raises(EvalLeak):
        train(labeled)


def test_train_refuses_beside_a_running_server(labeled, monkeypatch, tmp_path):
    use(monkeypatch, FakeBackend())
    pidfile = labeled.config.runs_dir / "serve.pid"
    pidfile.parent.mkdir(parents=True, exist_ok=True)
    pidfile.write_text(str(os.getpid()))
    with pytest.raises(RuntimeError, match="model server is running"):
        train(labeled)


def test_train_refuses_beside_loaded_ollama(labeled, monkeypatch):
    use(monkeypatch, FakeBackend())
    monkeypatch.setattr(preflight, "ollama_loaded", lambda: ["qwen3:14b"])
    with pytest.raises(RuntimeError, match="ollama"):
        train(labeled)


def test_run_id_follows_settings(ctx):
    a = run_id(ctx, "abc", None)
    ctx.config.train.hyperparameters.rank = 8
    assert run_id(ctx, "abc", None) != a
    assert run_id(ctx, "abd", None) != run_id(ctx, "abc", None)


def test_run_id_ignores_unset_new_settings(ctx):
    # Ids from before warm_start and max_hours existed must still match, or
    # an unchanged dataset retrains from scratch.
    before = run_id(ctx, "abc", None)
    ctx.config.train.warm_start = WarmStart()
    assert run_id(ctx, "abc", "smoke-x") != before
    ctx.config.train.warm_start = None
    ctx.config.train.max_hours = 6
    assert run_id(ctx, "abc", None) != before
    ctx.config.train.max_hours = None
    assert run_id(ctx, "abc", None) == before


def test_torch_backend_spec(make_config, tmp_path):
    cfg = make_config()
    backend = TorchBackend(cfg)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    command = backend.train_command(run_dir, 30, None)
    assert command[2:] == ["train", str(run_dir / "spec.json")]
    spec = json.loads((run_dir / "spec.json").read_text())
    assert spec["hyperparameters"]["max_steps"] == 30
    assert spec["base_model"] == cfg.base_model and spec["attn"] == "eager"
    server = backend.server_command(Path("/a"), "127.0.0.1", 9000, "smoke")
    served = json.loads(Path(server[-1]).read_text())
    assert served["adapter"] == "/a" and served["host"] == "127.0.0.1"


def test_torch_backend_refuses_qlora(make_config, tmp_path):
    cfg = make_config(**{"train.method": "qlora"})
    with pytest.raises(NotImplementedError, match="bitsandbytes"):
        TorchBackend(cfg).train_command(tmp_path, 30, None)


def test_steps_from_epochs(make_config):
    cfg = make_config(**{"train.hyperparameters": {"epochs": 2, "batch_size": 2, "grad_accum": 2}})
    assert TorchBackend(cfg).steps(10) == 5


def test_mlx_backend_config_and_server(make_config, tmp_path):
    cfg = make_config(
        **{"train.backend": "mlx", "chat_template_kwargs": {"enable_thinking": False}}
    )
    backend = MlxBackend(cfg)
    run_dir = tmp_path / "run"
    (run_dir / "adapters").mkdir(parents=True)
    (run_dir / "adapters" / "adapters.safetensors").write_bytes(b"")
    command = backend.train_command(run_dir, 30, None)
    assert command[1:4] == ["-m", "mlx_lm", "lora"]
    settings = yaml.safe_load((run_dir / "mlx-lora.yaml").read_text())
    assert settings["iters"] == 30 and settings["mask_prompt"] is True
    assert settings["lora_parameters"]["keys"][0] == "self_attn.q_proj"
    assert settings["lora_parameters"]["scale"] == 2.0
    assert settings["resume_adapter_file"].endswith("adapters.safetensors")
    server = backend.server_command(run_dir / "adapters", "127.0.0.1", 9000, "smoke")
    assert server[1:4] == ["-m", "mlx_lm", "server"]
    assert server[server.index("--host") + 1] == "127.0.0.1"
    assert json.loads(server[server.index("--chat-template-args") + 1]) == {
        "enable_thinking": False
    }
    assert server[-2:] == ["--adapter-path", str(run_dir / "adapters")]


def test_mlx_metrics_parse_the_032_table():
    backend = MlxBackend.__new__(MlxBackend)
    text = (
        "  mlx_lm.lora\n"
        "    10    1.234 ↓    512    5.0k\n"
        "    10    val 2.500    1.00s\n"
        "  save  0000010_adapters.safetensors\n"
        "    20    0.987 ↓    498    10.1k\n"
        "    20    val 2.100    1.02s\n"
    )
    assert backend.read_metrics(None, text) == {"final_train_loss": 0.987, "valid_loss": 2.1}


def test_backend_train_times_backends_that_do_not(make_config, tmp_path, monkeypatch):
    backend = MlxBackend(make_config(**{"train.backend": "mlx"}))
    monkeypatch.setattr(
        backend,
        "train_command",
        lambda *a: ["python3", "-c", "print('    1    0.5 ↓    9    0.1k')"],
    )
    write_jsonl(tmp_path / "data" / "train.jsonl", [{"messages": []}])
    lines = []
    metrics = backend.train(tmp_path, 1, None, lines.append)
    assert metrics["final_train_loss"] == 0.5
    assert metrics["seconds"] > 0 and metrics["steps_timed"] == 1
    assert lines == ["train:     1    0.5 ↓    9    0.1k"]


def test_mlx_metrics_parse():
    backend = MlxBackend.__new__(MlxBackend)
    text = (
        "Iter 10: Train loss 1.234, ...\nIter 10: Val loss 2.5, Val took 1s\nIter 20: Val loss 2.1"
    )
    assert backend.read_metrics(None, text) == {"final_train_loss": 1.234, "valid_loss": 2.1}


@pytest.mark.slow
def test_real_torch_smoke_train(labeled):
    result = train(labeled)
    assert labeled.registry.get_run(result["run"])["status"] == "succeeded"


def test_cuda_backend_trains_like_torch_and_refuses_vllm(make_config, tmp_path):
    from flywheel.backends import CudaBackend, get_backend

    cfg = make_config(**{"train.backend": "cuda"})
    backend = get_backend(cfg)
    assert isinstance(backend, CudaBackend)
    assert backend.train_command(tmp_path, 30, None)[2] == "train"
    assert backend.server_command(None, "127.0.0.1", 9000, "m")[2] == "serve"
    cfg = make_config(**{"train.backend": "cuda", "serve.engine": "vllm"})
    with pytest.raises(NotImplementedError, match="vLLM"):
        get_backend(cfg).server_command(None, "127.0.0.1", 9000, "m")


def test_torch_and_mlx_refuse_vllm(make_config):
    from flywheel.backends import get_backend

    for backend in ("torch", "mlx"):
        cfg = make_config(**{"train.backend": backend, "serve.engine": "vllm"})
        with pytest.raises(NotImplementedError):
            get_backend(cfg).server_command(None, "127.0.0.1", 9000, "m")


def test_torch_scores_with_builtin_server_when_serving_on_ollama(make_config, tmp_path):
    # The gate answers eval rows through this server; only day serving uses ollama.
    from flywheel.backends import get_backend

    cfg = make_config(
        **{
            "train.backend": "torch",
            "serve.engine": "ollama",
            "serve.ollama": {"llama_cpp": str(tmp_path)},
        }
    )
    assert get_backend(cfg).server_command(None, "127.0.0.1", 9000, "m")[2] == "serve"


def champion_on(ctx):
    """Train on the current labeled dataset and make that run the champion."""
    first = train(ctx)["run"]
    ctx.registry.record_decision("smoke", first, "base", 1, 0, 0.01, True, "pending_approval")
    from flywheel.stages.gate import promote

    promote(ctx, first, approve=True)
    return first


def add_labeled_rows(ctx, n):
    rows = load_version(ctx.registry.latest_dataset("smoke", "labeled")["path"])
    for _ in range(n):
        rows.append(
            ctx.task.with_label(
                ctx.task.normalize(
                    {"messages": [{"role": "user", "content": f"New {len(rows)}?"}]}
                ),
                "An answer.",
                "test",
            )
        )
    digest, path, _ = save_version(ctx.config.data_dir, "labeled", rows, {})
    ctx.registry.add_dataset("smoke", "labeled", digest, path, len(rows))


def test_warm_start_trains_new_rows_and_replay_from_the_champion(labeled, monkeypatch):
    backend = use(monkeypatch, FakeBackend())
    first = champion_on(labeled)
    labeled.config.train.warm_start = WarmStart(replay=1.0)
    add_labeled_rows(labeled, 4)
    result = train(labeled)
    run = labeled.registry.get_run(result["run"])
    params = json.loads(run["params"])
    assert params["parent"] == first
    assert params["new_rows"] == 4 and params["replay_rows"] == 4
    assert params["train_rows"] + params["valid_rows"] == 8
    assert backend.calls[-1]["init"] == Path(labeled.registry.get_run(first)["path"]) / "adapter"


def test_warm_start_with_nothing_new_trains_nothing(labeled, monkeypatch):
    backend = use(monkeypatch, FakeBackend())
    champion_on(labeled)
    labeled.config.train.warm_start = WarmStart()
    assert train(labeled) == {"run": None, "skipped": True}
    assert len(backend.calls) == 1


def test_warm_start_waits_for_min_new_rows(labeled, monkeypatch):
    backend = use(monkeypatch, FakeBackend())
    first = champion_on(labeled)
    labeled.config.train.warm_start = WarmStart(min_new_rows=5)
    add_labeled_rows(labeled, 4)
    assert train(labeled) == {"run": None, "skipped": True}
    labeled.config.train.warm_start = WarmStart()
    assert train(labeled)["run"] != first
    assert len(backend.calls) == 2


@pytest.fixture
def attempted(labeled, monkeypatch):
    """A champion, and one finished run from it on 5 new rows."""
    backend = use(monkeypatch, FakeBackend())
    champion = champion_on(labeled)
    labeled.config.train.warm_start = WarmStart(min_new_rows=5)
    add_labeled_rows(labeled, 5)
    return labeled, backend, champion, train(labeled)["run"]


def test_warm_start_waits_for_min_new_rows_since_the_last_attempt(attempted):
    ctx, backend, champion, attempt = attempted
    logs = []
    ctx.log = logs.append
    add_labeled_rows(ctx, 4)
    assert train(ctx) == {"run": None, "skipped": True}
    assert len(backend.calls) == 2
    assert f"4 rows have arrived since {attempt}" in logs[-1]
    assert f"champion {champion}, waiting for 5" in logs[-1]
    add_labeled_rows(ctx, 1)
    params = json.loads(ctx.registry.get_run(train(ctx)["run"])["params"])
    assert params["new_rows"] == 10
    add_labeled_rows(ctx, 4)
    assert train(ctx) == {"run": None, "skipped": True}


def test_a_finished_attempt_is_still_returned_for_the_gate(attempted):
    ctx, backend, _, attempt = attempted
    assert train(ctx) == {"run": attempt, "skipped": True}
    assert len(backend.calls) == 2


def test_a_failed_run_does_not_count_as_an_attempt(labeled, monkeypatch):
    use(monkeypatch, FakeBackend())
    champion_on(labeled)
    labeled.config.train.warm_start = WarmStart(min_new_rows=5)
    add_labeled_rows(labeled, 5)
    use(monkeypatch, FakeBackend(fail=True))
    with pytest.raises(RuntimeError, match="boom"):
        train(labeled)
    use(monkeypatch, FakeBackend())
    add_labeled_rows(labeled, 1)
    assert train(labeled)["run"] is not None


def test_a_failed_run_is_retried_without_waiting(attempted, monkeypatch):
    ctx, _, _, _ = attempted
    ctx.config.train.warm_start.min_new_rows = 1
    add_labeled_rows(ctx, 1)
    use(monkeypatch, FakeBackend(fail=True))
    with pytest.raises(RuntimeError, match="boom"):
        train(ctx)
    ctx.config.train.warm_start.min_new_rows = 5
    use(monkeypatch, FakeBackend())
    assert train(ctx)["run"] is not None


@pytest.mark.parametrize("change", ["learning_rate", "replay"])
def test_a_changed_recipe_trains_without_waiting(attempted, change):
    ctx, backend, _, attempt = attempted
    if change == "learning_rate":
        ctx.config.train.hyperparameters.learning_rate = 1e-5
    else:
        ctx.config.train.warm_start.replay = 0.5
    assert train(ctx)["run"] not in {None, attempt}
    assert len(backend.calls) == 3


def test_a_run_from_an_earlier_champion_does_not_count_as_an_attempt(attempted):
    ctx, backend, champion, _ = attempted
    ctx.registry.set_champion("smoke", "other")
    source = ctx.registry.get_run(champion)
    ctx.registry.upsert_run(
        "other",
        "smoke",
        source["dataset"],
        source["backend"],
        "succeeded",
        source["path"],
        json.loads(source["params"]),
    )
    assert train(ctx)["run"] is not None
    assert len(backend.calls) == 3


def test_a_full_retrain_does_not_wait_for_rows_since_the_last_run(labeled, monkeypatch):
    backend = use(monkeypatch, FakeBackend())
    train(labeled)
    add_labeled_rows(labeled, 1)
    assert train(labeled)["run"] is not None
    assert len(backend.calls) == 2


@pytest.fixture(params=["warm start", "full retrain"])
def rejected(request, labeled, monkeypatch):
    """A champion that has just turned down two candidates in a row."""
    backend = use(monkeypatch, FakeBackend())
    champion = champion_on(labeled)
    if request.param == "warm start":
        labeled.config.train.warm_start = WarmStart()
    labeled.config.gate.max_rejections = 2
    for _ in range(2):
        decide(labeled, champion, "rejected")
    add_labeled_rows(labeled, 1)
    return labeled, backend, champion


def decide(ctx, champion, action):
    add_labeled_rows(ctx, 1)
    run = train(ctx)["run"]
    ctx.registry.record_decision("smoke", run, champion, 0.1, 0.2, 0.01, False, action)


def test_training_pauses_after_repeated_rejections(rejected):
    ctx, backend, _ = rejected
    logs = []
    ctx.log = logs.append
    assert train(ctx) == {"run": None, "skipped": True, "paused_after": 2}
    assert len(backend.calls) == 3
    assert "rejected the last 2 candidates" in logs[-1]


@pytest.mark.parametrize("change", ["recipe", "champion", "limit"])
def test_a_change_resumes_paused_training(rejected, change):
    ctx, backend, champion = rejected
    if change == "recipe":
        ctx.config.train.hyperparameters.learning_rate = 1e-5
    elif change == "champion":
        ctx.registry.set_champion("smoke", ctx.registry.decisions("smoke")[-1]["run"])
    else:
        ctx.config.gate.max_rejections = 3
    assert train(ctx)["run"] is not None
    assert len(backend.calls) == 4


def test_a_passing_candidate_restarts_the_count(rejected):
    ctx, _, champion = rejected
    ctx.config.gate.max_rejections = 3
    decide(ctx, champion, "pending_approval")
    decide(ctx, champion, "rejected")
    ctx.config.gate.max_rejections = 2
    add_labeled_rows(ctx, 1)
    assert train(ctx)["run"] is not None


def test_an_interrupted_run_is_resumed_while_training_is_paused(rejected, monkeypatch):
    ctx, _, _ = rejected
    ctx.config.gate.max_rejections = 3
    use(monkeypatch, FakeBackend(fail=True))
    with pytest.raises(RuntimeError, match="boom"):
        train(ctx)
    ctx.config.gate.max_rejections = 2
    use(monkeypatch, FakeBackend())
    assert train(ctx)["run"] is not None


def test_min_new_rows_leaves_run_ids_unchanged(labeled):
    from flywheel.stages.train import run_id

    labeled.config.train.warm_start = WarmStart()
    before = run_id(labeled, "d", "p")
    labeled.config.train.warm_start = WarmStart(min_new_rows=50)
    assert run_id(labeled, "d", "p") == before


def test_attention_chunk_reaches_the_worker_and_leaves_run_ids_unchanged(
    make_config, labeled, tmp_path
):
    from flywheel.stages.train import run_id

    before = run_id(labeled, "d", None)
    labeled.config.train.attention_chunk = 2048
    assert run_id(labeled, "d", None) == before
    cfg = make_config()
    cfg.train.attention_chunk = 2048
    TorchBackend(cfg).train_command(tmp_path, 30, None)
    assert json.loads((tmp_path / "spec.json").read_text())["attention_chunk"] == 2048


def test_warm_start_from_base_trains_everything(labeled, monkeypatch):
    backend = use(monkeypatch, FakeBackend())
    labeled.config.train.warm_start = WarmStart()
    params = json.loads(labeled.registry.get_run(train(labeled)["run"])["params"])
    assert params["parent"] is None and params["train_rows"] == 13
    assert backend.calls[0]["init"] is None


def test_warm_start_refuses_a_changed_lora_shape(labeled, monkeypatch):
    use(monkeypatch, FakeBackend())
    champion_on(labeled)
    labeled.config.train.warm_start = WarmStart()
    labeled.config.train.hyperparameters.rank = 8
    add_labeled_rows(labeled, 2)
    with pytest.raises(ValueError, match="rank"):
        train(labeled)


def test_max_hours_caps_steps_at_the_measured_step_time(labeled, monkeypatch):
    backend = use(monkeypatch, FakeBackend(seconds=100 * 36.0))  # 36 s a step
    champion_on(labeled)
    labeled.config.train.max_hours = 0.1  # 360 s: 10 steps
    add_labeled_rows(labeled, 1)
    train(labeled)
    assert backend.calls[-1]["steps"] == 10


def test_max_hours_without_a_measurement_does_not_cap(labeled, monkeypatch):
    backend = use(monkeypatch, FakeBackend())
    labeled.config.train.max_hours = 0.1
    train(labeled)
    assert backend.calls[0]["steps"] == 100
    assert any("no measured step time" in line for line in labeled.lines)


def test_a_resumed_run_keeps_its_step_count(labeled, monkeypatch):
    use(monkeypatch, FakeBackend(fail=True))
    with pytest.raises(RuntimeError):
        train(labeled)
    rid = labeled.registry.query("SELECT id FROM runs")[0]["id"]
    labeled.registry.execute(
        "UPDATE runs SET params=json_set(params, '$.steps', 7) WHERE id=?", (rid,)
    )
    backend = use(monkeypatch, FakeBackend())
    train(labeled)
    assert backend.calls[0]["steps"] == 7


def test_torch_spec_carries_the_init_adapter(make_config, tmp_path):
    backend = TorchBackend(make_config())
    backend.train_command(tmp_path, 30, Path("/champ/adapter"))
    assert json.loads((tmp_path / "spec.json").read_text())["init_adapter"] == "/champ/adapter"


def test_mlx_starts_from_the_init_adapter_when_it_has_none_of_its_own(make_config, tmp_path):
    backend = MlxBackend(make_config(**{"train.backend": "mlx"}))
    backend.train_command(tmp_path, 30, Path("/champ/adapters"))
    settings = yaml.safe_load((tmp_path / "mlx-lora.yaml").read_text())
    assert settings["resume_adapter_file"] == "/champ/adapters/adapters.safetensors"


def test_mlx_refuses_weighted_rows(make_config, tmp_path, monkeypatch):
    monkeypatch.setattr(Backend, "train", lambda *args: pytest.fail("trained without the weights"))
    backend = MlxBackend(make_config(**{"train.backend": "mlx"}))
    write_jsonl(tmp_path / "data" / "train.jsonl", [{"messages": []}, {"weight": 12}])
    with pytest.raises(BackendError, match="mlx backend cannot apply row weights"):
        backend.train(tmp_path, 30, None, print)


def test_mlx_trains_rows_without_weights(make_config, tmp_path, monkeypatch):
    monkeypatch.setattr(Backend, "train", lambda *args: {"steps": 30})
    backend = MlxBackend(make_config(**{"train.backend": "mlx"}))
    write_jsonl(tmp_path / "data" / "train.jsonl", [{"messages": []}, {"weight": 1.0}])
    assert backend.train(tmp_path, 30, None, print) == {"steps": 30}


def test_fill_sampling_leaves_run_ids_unchanged(ctx, make_config):
    ollama = {"llama_cpp": "llama.cpp", "parameters": {"temperature": 0.6}}
    before = run_id(ctx, "d", None)
    for extra in ({}, {"fill_sampling": True}):
        ctx.config = make_config(**{"serve.ollama": {**ollama, **extra}})
        assert run_id(ctx, "d", None) == before
