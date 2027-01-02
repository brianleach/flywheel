import socket
import subprocess
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from flywheel import doctor, preflight
from flywheel.cli import app
from flywheel.config import load_config
from flywheel.starter import write_starter


@pytest.fixture
def quiet_box(monkeypatch):
    monkeypatch.setattr(preflight, "problems", lambda runs, backend: ([], []))


def fake_probe(monkeypatch, returncode=0, stdout="gpu 7.2", stderr=""):
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)

    monkeypatch.setattr(subprocess, "run", run)
    return calls


def test_a_ready_machine_passes(make_config, monkeypatch, quiet_box):
    fake_probe(monkeypatch)
    results = doctor.checks(make_config())
    assert all(ok for ok, _ in results), results
    assert any("eval set: 4 rows" in m for _, m in results)


def test_missing_imports_and_no_gpu_are_reported(make_config, monkeypatch, quiet_box):
    fake_probe(monkeypatch, returncode=1, stderr="ModuleNotFoundError: No module named 'peft'")
    ok, message = doctor.probe_backend(make_config())
    assert not ok and "peft" in message
    fake_probe(monkeypatch, stdout="cpu None")
    ok, message = doctor.probe_backend(make_config())
    assert not ok and "no GPU" in message


def test_mlx_probe_imports_mlx_lm(make_config, monkeypatch):
    calls = fake_probe(monkeypatch, stdout="Device(gpu, 0)")
    doctor.probe_backend(make_config(**{"train.backend": "mlx"}))
    assert "mlx_lm" in calls[0][-1]


def test_a_missing_interpreter_says_how_to_fix_it(make_config, tmp_path):
    cfg = make_config(**{"train.python": str(tmp_path / "nope" / "python")})
    ok, message = doctor.probe_backend(cfg)
    assert not ok and "FLYWHEEL_PYTHON" in message


def test_busy_port_missing_source_and_bad_eval_fail(make_config, monkeypatch, quiet_box, tmp_path):
    fake_probe(monkeypatch)
    cfg = make_config()
    cfg.eval.path = tmp_path / "missing.jsonl"
    cfg.sources[0].path = tmp_path / "gone.jsonl"
    with socket.socket() as s:
        s.bind(("127.0.0.1", cfg.serve.port))
        failed = [m for ok, m in doctor.checks(cfg) if not ok]
    assert any("gone.jsonl does not exist" in m for m in failed)
    assert any(m.startswith("eval set") for m in failed)
    assert any(f"port {cfg.serve.port}" in m for m in failed)


def test_cli_doctor_exits_1_when_something_needs_fixing(make_config, monkeypatch, quiet_box):
    fake_probe(monkeypatch, stdout="cpu None")
    make_config()
    path = next((make_config().root / "configs").glob("*.yaml"))
    result = CliRunner().invoke(app, ["doctor", "--config", str(path)])
    assert result.exit_code == 1 and "FIX" in result.stdout


def test_starter_config_loads_and_is_not_overwritten(tmp_path):
    path = write_starter(tmp_path / "configs", "pinball", "mlx", "Qwen/Qwen3-0.6B")
    cfg = load_config(path)
    assert cfg.name == "pinball" and cfg.train.backend == "mlx"
    assert cfg.eval.path == tmp_path / "data-in" / "pinball" / "eval.jsonl"
    with pytest.raises(FileExistsError):
        write_starter(tmp_path / "configs", "pinball", "mlx", "Qwen/Qwen3-0.6B")
