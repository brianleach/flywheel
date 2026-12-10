import json
from pathlib import Path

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


def test_the_server_exports_on_start_and_unloads_on_stop(ctx, make_config, monkeypatch):
    ctx.config = make_config(**{"serve.engine": "ollama", "serve.ollama": OLLAMA})
    exported, posts = [], []
    monkeypatch.setattr(ollama_engine, "export", lambda c, r: exported.append(r))

    def fake_post(url, json, timeout):
        posts.append(json)
        return httpx.Response(200, request=httpx.Request("POST", url))

    monkeypatch.setattr(ollama_engine.httpx, "post", fake_post)
    OllamaServer(ctx, "base").start().stop()
    assert exported == ["base"]
    assert [p["keep_alive"] for p in posts] == [-1, 0]


def test_a_template_drops_the_gguf_template_and_lands_in_the_modelfile(
    ctx, make_config, monkeypatch, tmp_path
):
    (tmp_path / "t.tmpl").write_text("<think></think>{{ .Prompt }}")
    parameters = {"temperature": 0.6, "top_k": 20, "stop": ["<a>", "<b>"]}
    ollama = {**OLLAMA, "template": "t.tmpl", "parameters": parameters}
    ctx.config = make_config(**{"serve.engine": "ollama", "serve.ollama": ollama})
    specs = []

    def fake_run(command, env=None):
        if command[2:3] == ["merge"]:
            specs.append(json.loads(Path(command[3]).read_text()))
        if command[0] == "/bin/quantize":
            open(command[2], "w").close()

    monkeypatch.setattr(ollama_engine, "run", fake_run)
    export(ctx, "base")
    assert specs[0]["drop_chat_template"] is True
    text = (ctx.config.artifacts_dir / "export" / "base" / "Modelfile").read_text()
    assert 'TEMPLATE """<think></think>{{ .Prompt }}"""' in text
    assert "PARAMETER temperature 0.6" in text and "PARAMETER top_k 20\n" in text
    assert 'PARAMETER stop "<a>"' in text and 'PARAMETER stop "<b>"' in text


def test_without_a_template_the_gguf_keeps_its_own(ctx, make_config, monkeypatch):
    ctx.config = make_config(**{"serve.engine": "ollama", "serve.ollama": OLLAMA})
    specs = []

    def fake_run(command, env=None):
        if command[2:3] == ["merge"]:
            specs.append(json.loads(Path(command[3]).read_text()))
        if command[0] == "/bin/quantize":
            open(command[2], "w").close()

    monkeypatch.setattr(ollama_engine, "run", fake_run)
    export(ctx, "base")
    assert specs[0]["drop_chat_template"] is False
    modelfile = ctx.config.artifacts_dir / "export" / "base" / "Modelfile"
    assert "TEMPLATE" not in modelfile.read_text()
