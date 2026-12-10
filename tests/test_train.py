import json
import os
from pathlib import Path

import pytest
import yaml

from flywheel import preflight
from flywheel.backends import MlxBackend, TorchBackend
from flywheel.datasets import save_version
from flywheel.stages import train as train_module
from flywheel.stages.collect import collect
from flywheel.stages.label import label
from flywheel.stages.train import EvalLeak, run_id, train


class FakeBackend:
    name = "fake"

    def __init__(self, fail=False):
        self.fail = fail
        self.calls = 0

    def train(self, run_dir, train_rows, log):
        self.calls += 1
        if self.fail:
            raise RuntimeError("boom")
        assert (run_dir / "data" / "train.jsonl").exists()
        (run_dir / "adapter").mkdir(parents=True)
        return {"final_train_loss": 0.1, "train_rows": train_rows}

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
    assert second["skipped"] and backend.calls == 1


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
    a = run_id(ctx, "abc")
    ctx.config.train.hyperparameters.rank = 8
    assert run_id(ctx, "abc") != a
    assert run_id(ctx, "abd") != run_id(ctx, "abc")


def test_torch_backend_spec(make_config, tmp_path):
    cfg = make_config()
    backend = TorchBackend(cfg)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    command = backend.train_command(run_dir, 13)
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
        TorchBackend(cfg).train_command(tmp_path, 13)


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
    command = backend.train_command(run_dir, 13)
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
    assert backend.train_command(tmp_path, 13)[2] == "train"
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
