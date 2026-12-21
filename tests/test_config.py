import pytest
from pydantic import ValidationError

from flywheel.config import FileSource, load_config
from flywheel.policy import PolicyViolation


def test_smoke_config_loads_and_resolves_paths(make_config, tmp_path):
    cfg = make_config()
    assert cfg.root == tmp_path
    assert cfg.eval.path == tmp_path / "tests/fixtures/smoke/eval.jsonl"
    assert isinstance(cfg.sources[0], FileSource)
    assert cfg.sources[0].path.is_absolute()
    assert cfg.db_path == tmp_path / "runs" / "flywheel.db"
    assert cfg.train.python is None


def test_config_paths_do_not_depend_on_cwd(make_config, tmp_path, monkeypatch):
    cfg = make_config()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    reloaded = load_config(cfg.root / "configs" / "smoke.yaml")
    assert reloaded.root == tmp_path
    assert reloaded.eval.path == tmp_path / "tests/fixtures/smoke/eval.jsonl"


def test_relative_paths_resolve_against_the_config_base(make_config, tmp_path):
    cfg = make_config(
        **{
            "train.python": ".venv/bin/python",
            "serve.ollama": {
                "llama_cpp": "llama.cpp",
                "quantize": "bin/llama-quantize",
            },
        }
    )
    assert cfg.train.python == tmp_path / ".venv" / "bin" / "python"
    assert cfg.serve.ollama.llama_cpp == tmp_path / "llama.cpp"
    assert cfg.serve.ollama.quantize == tmp_path / "bin" / "llama-quantize"


def test_machine_settings_come_from_the_environment(make_config, monkeypatch):
    monkeypatch.setenv("FLYWHEEL_BACKEND", "mlx")
    monkeypatch.setenv("FLYWHEEL_PYTHON", "~/venvs/x/bin/python")
    cfg = make_config()
    assert cfg.train.backend == "mlx"
    assert cfg.train.python.is_absolute() and "~" not in str(cfg.train.python)


def test_an_unknown_backend_from_the_environment_is_rejected(make_config, monkeypatch):
    monkeypatch.setenv("FLYWHEEL_BACKEND", "tpu")
    with pytest.raises(ValidationError):
        make_config()


def test_unknown_keys_are_rejected(make_config):
    with pytest.raises(ValidationError):
        make_config(**{"train.hyperparameters.rnak": 8})


def test_local_only_rejects_remote_teacher_in_config(make_config):
    with pytest.raises((PolicyViolation, ValidationError)):
        make_config(**{"labeler.teacher": {"base_url": "https://api.openai.com/v1", "model": "x"}})


def test_local_only_rejects_remote_log_sink(make_config):
    with pytest.raises((PolicyViolation, ValidationError)):
        make_config(**{"serve.log": {"sink": "http://10.0.0.5:9000/logs"}})


def test_allow_remote_accepts_remote_teacher(make_config):
    cfg = make_config(
        data_policy="allow-remote",
        **{"labeler.teacher": {"base_url": "https://api.openai.com/v1", "model": "x"}},
    )
    assert cfg.labeler.teacher.base_url.startswith("https://")


def test_judge_metric_needs_a_judge(make_config):
    with pytest.raises(ValidationError):
        make_config(**{"eval.metric": "judge"})


def test_command_metric_needs_a_command(make_config):
    with pytest.raises(ValidationError, match="eval.command"):
        make_config(**{"eval.metric": "command"})


def test_home_paths_expand(make_config):
    cfg = make_config(**{"eval.path": "~/somewhere/eval.jsonl"})
    assert "~" not in str(cfg.eval.path) and cfg.eval.path.is_absolute()


def test_eval_sample_is_fixed(make_config):
    from flywheel.evalset import load_eval
    from flywheel.tasks import get_task

    task = get_task("lora-llm")
    a = load_eval(make_config(**{"eval.sample": 2, "eval.seed": 1}), task)
    b = load_eval(make_config(**{"eval.sample": 2, "eval.seed": 1}), task)
    assert len(a.rows) == 2 and a.hash == b.hash
