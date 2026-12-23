from types import SimpleNamespace

from typer.testing import CliRunner

from flywheel import __version__
from flywheel.cli import app

runner = CliRunner()


def test_version():
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.stdout


def test_night_runs_every_config_after_a_failure(tmp_path, monkeypatch):
    import flywheel.cli as cli
    import flywheel.pipeline as pipeline

    a, b = tmp_path / "a.yaml", tmp_path / "b.yaml"
    a.write_text("a")
    b.write_text("b")
    ran = []

    def fake_run(ctx, stage, capture):
        ran.append(ctx)
        if ctx == a:
            raise RuntimeError("boom")

    monkeypatch.setattr(cli, "_context", lambda config: config)
    monkeypatch.setattr(pipeline, "run_stages", fake_run)
    result = runner.invoke(app, ["night", "-c", str(a), "-c", str(b)])
    assert ran == [a, b]
    assert result.exit_code == 1
    assert "a.yaml failed" in result.stdout


def test_night_captures_for_every_config_that_loads(tmp_path, monkeypatch):
    import flywheel.cli as cli
    import flywheel.pipeline as pipeline

    paths = [tmp_path / f"{name}.yaml" for name in ("bad", "a", "b")]
    for path in paths:
        path.write_text("")

    def fake_context(config):
        if config.stem == "bad":
            raise ValueError("not a config")
        return SimpleNamespace(config=config.stem)

    ran = []
    monkeypatch.setattr(cli, "_context", fake_context)
    monkeypatch.setattr(
        pipeline, "run_stages", lambda ctx, stage, capture: ran.append((ctx.config, capture))
    )
    args = ["night", *(word for path in paths for word in ("-c", str(path)))]
    result = runner.invoke(app, [*args, "--capture"])
    assert ran == [("a", ["a", "b"]), ("b", ["a", "b"])]
    assert result.exit_code == 1 and "bad.yaml failed" in result.stdout
    ran.clear()
    runner.invoke(app, args)
    assert ran == [("a", []), ("b", [])]


def test_run_requires_config():
    result = runner.invoke(app, ["run"])
    assert result.exit_code != 0


def test_init_writes_under_an_explicit_project_dir(tmp_path):
    result = runner.invoke(app, ["init", "pinball", "--dir", str(tmp_path)])
    assert result.exit_code == 0, result.stdout
    assert (tmp_path / "configs" / "pinball.yaml").exists()
    assert str(tmp_path / "configs" / "pinball.yaml") in result.stdout
