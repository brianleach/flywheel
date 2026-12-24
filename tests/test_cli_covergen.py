from typer.testing import CliRunner

from flywheel.cli import app

runner = CliRunner()


def test_drain_passes_one_context_per_config_and_reports_failures(tmp_path, monkeypatch):
    import flywheel.cli as cli
    import flywheel.pipeline as pipeline
    import flywheel.stages as stages

    a, b = tmp_path / "a.yaml", tmp_path / "b.yaml"
    a.write_text("")
    b.write_text("")
    calls = []
    failures = ["a"]

    class FakeContext:
        @staticmethod
        def from_config(cfg, log):
            return f"ctx:{cfg}"

    def fake_drain(ctxs, seconds, log):
        calls.append((ctxs, seconds))
        return failures

    monkeypatch.setattr(cli, "load_config", lambda path: path.stem)
    monkeypatch.setattr(stages, "Context", FakeContext)
    monkeypatch.setattr(pipeline, "drain", fake_drain)

    args = ["drain", "-c", str(a), "-c", str(b), "--quiet-minutes", "2"]
    result = runner.invoke(app, args)
    assert calls == [(["ctx:a", "ctx:b"], 120.0)]
    assert result.exit_code == 1

    calls.clear()
    failures = []
    result = runner.invoke(app, args)
    assert calls == [(["ctx:a", "ctx:b"], 120.0)]
    assert result.exit_code == 0


def test_status_prints_champion_recent_runs_and_last_five_decisions(tmp_path, monkeypatch):
    import flywheel.cli as cli
    import flywheel.stages as stages

    config = tmp_path / "a.yaml"
    config.write_text("")
    queries = []

    class FakeRegistry:
        def champion(self, name):
            return f"{name}-0003"

        def query(self, sql, params):
            queries.append((sql, params))
            return [
                {"id": "0003", "status": "gated", "dataset": "ds-7"},
                {"id": "0002", "status": "failed", "dataset": "ds-6"},
            ]

        def decisions(self, name):
            return [
                {"run": f"000{i}", "champion": "0001", "action": "approved"} for i in range(1, 7)
            ]

    class FakeConfig:
        name = "m"

    class FakeContext:
        config = FakeConfig()
        registry = FakeRegistry()

        @staticmethod
        def from_config(cfg, log):
            return FakeContext()

    monkeypatch.setattr(cli, "load_config", lambda path: path.stem)
    monkeypatch.setattr(stages, "Context", FakeContext)

    result = runner.invoke(app, ["status", "-c", str(config)])
    assert result.exit_code == 0
    assert result.output.splitlines() == [
        "champion: m-0003",
        "run 0003  gated  dataset ds-7",
        "run 0002  failed  dataset ds-6",
        "gate 0002 vs 0001: approved",
        "gate 0003 vs 0001: approved",
        "gate 0004 vs 0001: approved",
        "gate 0005 vs 0001: approved",
        "gate 0006 vs 0001: approved",
    ]
    assert queries == [("SELECT * FROM runs WHERE model=? ORDER BY created DESC LIMIT 5", ("m",))]


def test_promote_reports_permission_error_from_gate(tmp_path, monkeypatch):
    import flywheel.cli as cli
    import flywheel.stages as stages
    import flywheel.stages.gate as gate

    config = tmp_path / "a.yaml"
    config.write_text("")

    class FakeContext:
        @staticmethod
        def from_config(cfg, log):
            return f"ctx:{cfg}"

    def fake_promote(ctx, run_id, approve, note):
        raise PermissionError(f"{run_id} is not gated ({ctx}, approve={approve}, note={note})")

    monkeypatch.setattr(cli, "load_config", lambda path: path.stem)
    monkeypatch.setattr(stages, "Context", FakeContext)
    monkeypatch.setattr(gate, "promote", fake_promote)

    result = runner.invoke(app, ["promote", "r1", "-c", str(config), "--approve", "--note", "n"])
    assert result.exit_code == 1
    assert "r1 is not gated (ctx:a, approve=True, note=n)" in result.output


def test_init_reports_existing_config_and_exits_one(tmp_path, monkeypatch):
    import flywheel.starter as starter

    def fake_write_starter(directory, name, backend, base_model):
        raise FileExistsError(f"{directory / (name + '.yaml')} exists")

    monkeypatch.setattr(starter, "write_starter", fake_write_starter)

    result = runner.invoke(app, ["init", "m", "--dir", str(tmp_path)])
    assert result.exit_code == 1
    assert result.output == f"{tmp_path / 'configs' / 'm.yaml'} exists\n"
