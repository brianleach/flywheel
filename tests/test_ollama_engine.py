import httpx
import pytest
from pydantic import ValidationError

from flywheel import ollama_engine
from flywheel.ollama_engine import OllamaServer, export, tag
from flywheel.policy import PolicyViolation

OLLAMA = {"llama_cpp": "llama.cpp", "quantize": "/bin/quantize"}


def test_the_ollama_engine_needs_its_settings(make_config):
    with pytest.raises(ValidationError):
        make_config(**{"serve.engine": "ollama"})


def test_local_only_rejects_a_remote_ollama_in_config(make_config):
    with pytest.raises((PolicyViolation, ValidationError)):
        make_config(**{"serve.ollama": {**OLLAMA, "base_url": "http://10.0.0.5:11434"}})


def test_local_only_refuses_a_remote_ollama_past_config_validation(ctx, make_config):
    ctx.config = make_config(**{"serve.engine": "ollama", "serve.ollama": OLLAMA})
    ctx.config.serve.ollama.base_url = "http://10.0.0.5:11434"
    with pytest.raises(PolicyViolation):
        OllamaServer(ctx, "base")


def test_export_merges_converts_quantizes_and_creates(ctx, make_config, monkeypatch):
    ctx.config = make_config(**{"serve.engine": "ollama", "serve.ollama": OLLAMA})
    commands = []

    def fake_run(command, env=None):
        commands.append(command)
        if command[0] == "/bin/quantize":
            open(command[2], "w").close()

    monkeypatch.setattr(ollama_engine, "run", fake_run)
    name = export(ctx, "base")
    assert name == tag(ctx, "base") == f"flywheel-{ctx.config.name}:base"
    steps = [c[1] if c[0] != "/bin/quantize" and c[0] != "ollama" else c[0] for c in commands]
    assert steps[0].endswith("torch_worker.py") and commands[0][2] == "merge"
    assert steps[1].endswith("convert_hf_to_gguf.py")
    assert steps[2:] == ["/bin/quantize", "ollama"]
    out = ctx.config.artifacts_dir / "export" / "base"
    assert f"PARAMETER num_ctx {ctx.config.serve.ollama.num_ctx}" in (out / "Modelfile").read_text()

    commands.clear()
    export(ctx, "base")
    assert [c[0] for c in commands] == ["ollama"]  # the GGUF is kept; only create reruns


def test_the_server_exports_once_and_unloads_on_stop(ctx, make_config, monkeypatch):
    ctx.config = make_config(**{"serve.engine": "ollama", "serve.ollama": OLLAMA})
    exported, posts = [], []
    monkeypatch.setattr(ollama_engine, "exists", lambda c, r: bool(exported))
    monkeypatch.setattr(ollama_engine, "export", lambda c, r: exported.append(r))

    def fake_post(url, json, timeout):
        posts.append(json)
        return httpx.Response(200, request=httpx.Request("POST", url))

    monkeypatch.setattr(ollama_engine.httpx, "post", fake_post)
    server = OllamaServer(ctx, "base").start()
    OllamaServer(ctx, "base").start()
    server.stop()
    assert exported == ["base"]
    assert [p["keep_alive"] for p in posts] == [-1, -1, 0]
