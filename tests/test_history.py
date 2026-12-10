import pytest
from typer.testing import CliRunner

from flywheel.cli import app
from flywheel.history import cycles, render
from flywheel.registry import BASE
from flywheel.stages.gate import promote, rollback


def add_run(reg, rid, parent=None, new_rows=None, seconds=7200):
    params = {"train_rows": 90, "valid_rows": 10, "parent": parent}
    if new_rows is not None:
        params["new_rows"] = new_rows
    reg.upsert_run(rid, "smoke", "d", "torch", "running", "/x", params)
    reg.finish_run(rid, "succeeded", {"seconds": seconds})


def passed(reg, rid, champion, delta=0.05):
    details = {"delta": delta, "interval": [0.02, 0.08], "traffic": None}
    reg.record_decision(
        "smoke", rid, champion, 0.6, 0.55, 0.01, True, "pending_approval", "", details
    )


def test_history_has_a_line_per_run_with_gate_and_decision(ctx):
    reg = ctx.registry
    add_run(reg, "smoke-a")
    passed(reg, "smoke-a", BASE)
    promote(ctx, "smoke-a", approve=True)
    add_run(reg, "smoke-b", parent="smoke-a", new_rows=40)
    traffic = {"preferred": 0.4, "interval": [-0.3, 0.1]}
    details = {"delta": -0.02, "interval": [-0.05, 0.01], "traffic": traffic}
    reg.record_decision(
        "smoke", "smoke-b", "smoke-a", 0.6, 0.62, 0.01, False, "rejected", "", details
    )
    rows = cycles(reg, "smoke")
    assert [r["run"] for r in rows] == ["smoke-a", "smoke-b"]
    assert rows[0]["decision"] == "approved" and rows[0]["train_hours"] == 2
    assert rows[1]["parent"] == "smoke-a" and rows[1]["new_rows"] == 40
    assert rows[1]["delta"] == -0.02 and rows[1]["decision"] == "rejected"
    text = render(rows)
    assert "40% preferred" in text and "[-0.050, +0.010]" in text


def test_an_old_registry_gains_the_details_column(tmp_path):
    import sqlite3

    from flywheel.registry import Registry

    path = tmp_path / "old.db"
    db = sqlite3.connect(path)
    db.execute(
        "CREATE TABLE gate_decisions (id INTEGER PRIMARY KEY, model TEXT NOT NULL, "
        "run TEXT NOT NULL, champion TEXT NOT NULL, candidate_score REAL, champion_score REAL, "
        "margin REAL, passed INTEGER NOT NULL, action TEXT NOT NULL, note TEXT, "
        "created REAL NOT NULL)"
    )
    db.commit()
    db.close()
    reg = Registry(path)
    reg.record_decision("m", "r", BASE, 1, 0, 0.01, True, "pending_approval", "", {"delta": 1})
    assert reg.decisions("m")[0]["details"] == '{"delta": 1}'


def test_history_reads_decisions_from_before_details(ctx):
    reg = ctx.registry
    add_run(reg, "smoke-a")
    reg.record_decision("smoke", "smoke-a", BASE, 0.6, 0.4, 0.01, True, "pending_approval")
    assert cycles(reg, "smoke")[0]["delta"] == pytest.approx(0.2)


def test_rollback_restores_the_previous_champion_and_records_it(ctx):
    reg = ctx.registry
    for rid, champion in (("smoke-a", BASE), ("smoke-b", "smoke-a")):
        add_run(reg, rid)
        passed(reg, rid, champion)
        promote(ctx, rid, approve=True)
    assert rollback(ctx, note="worse on real use") == "smoke-a"
    assert reg.champion("smoke") == "smoke-a"
    last = reg.decisions("smoke")[-1]
    assert (last["action"], last["run"], last["champion"]) == ("rolled_back", "smoke-a", "smoke-b")
    assert rollback(ctx) == "smoke-b"


def test_rollback_from_the_first_champion_goes_to_base(ctx):
    add_run(ctx.registry, "smoke-a")
    passed(ctx.registry, "smoke-a", BASE)
    promote(ctx, "smoke-a", approve=True)
    assert rollback(ctx) == BASE


def test_rollback_with_no_champion_is_refused(ctx):
    with pytest.raises(PermissionError):
        rollback(ctx)
    config = ctx.config.root / "configs" / "smoke.yaml"
    result = CliRunner().invoke(app, ["rollback", "--config", str(config)])
    assert result.exit_code == 1 and "no earlier champion" in result.stdout
