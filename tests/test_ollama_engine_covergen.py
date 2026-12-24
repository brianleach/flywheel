import subprocess

import pytest

from flywheel import ollama_engine


def test_run_passes_the_command_and_env_to_subprocess(monkeypatch):
    calls = {}

    def fake_run(command, capture_output, text, env):
        calls.update(command=command, capture_output=capture_output, text=text, env=env)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(ollama_engine.subprocess, "run", fake_run)
    ollama_engine.run(["ollama", "create", "m"], {"HOME": "/tmp"})
    assert calls == {
        "command": ["ollama", "create", "m"],
        "capture_output": True,
        "text": True,
        "env": {"HOME": "/tmp"},
    }


def test_run_raises_with_the_tail_of_the_output_when_the_command_fails(monkeypatch):
    def fake_run(command, capture_output, text, env):
        return subprocess.CompletedProcess(command, 2, "out" * 1000, "boom")

    monkeypatch.setattr(ollama_engine.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError) as err:
        ollama_engine.run(["/bin/quantize", "a", "b"])
    message = str(err.value)
    assert message.startswith("/bin/quantize exited 2:\n")
    assert message.endswith("boom")
    assert len(message.split(":\n", 1)[1]) == 2000
