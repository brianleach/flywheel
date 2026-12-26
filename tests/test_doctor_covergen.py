import subprocess

from flywheel import doctor


def test_timeout_running_the_probe_is_reported(make_config, monkeypatch):
    def run(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", run)
    ok, message = doctor.probe_backend(make_config())
    assert not ok
    assert message.startswith("torch interpreter did not run: ")
    assert "120 seconds" in message


def test_an_unrunnable_interpreter_is_reported(make_config, monkeypatch):
    def run(command, **kwargs):
        raise OSError("Exec format error")

    monkeypatch.setattr(subprocess, "run", run)
    ok, message = doctor.probe_backend(make_config(**{"train.backend": "mlx"}))
    assert (ok, message) == (False, "mlx interpreter did not run: Exec format error")
