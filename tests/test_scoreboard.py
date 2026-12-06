from datetime import datetime

import pytest

from flywheel.config import Scoreboard
from flywheel.registry import Registry
from flywheel.scoreboard import compute, merged_hours, render

H = 3600.0


def test_merged_hours_clips_and_merges():
    assert merged_hours([(0, 2 * H), (H, 3 * H)], 0, 10 * H) == 3
    assert merged_hours([(0, 2 * H)], H, 10 * H) == 1
    assert merged_hours([(5 * H, 6 * H)], 0, 4 * H) == 0


def stage(reg, name, started, ended):
    sid = reg.start_stage("m", name)
    reg.execute("UPDATE stage_runs SET started=?, ended=? WHERE id=?", (started, ended, sid))


@pytest.fixture
def reg(tmp_path):
    return Registry(tmp_path / "db.sqlite")


def test_scoreboard_month_to_date(reg):
    start = datetime(2026, 12, 1).timestamp()
    now = start + 100 * H
    train = reg.start_stage("m", "train")
    reg.execute(
        "UPDATE stage_runs SET started=?, ended=? WHERE id=?", (start, start + 8 * H, train)
    )
    collect = reg.start_stage("m", "collect")
    reg.execute(
        "UPDATE stage_runs SET started=?, ended=? WHERE id=?", (start, start + 50 * H, collect)
    )
    session = reg.start_serve("m", "base")
    reg.execute(
        "UPDATE serve_sessions SET started=?, ended=?, prompt_tokens=?, completion_tokens=? "
        "WHERE id=?",
        (start + 10 * H, start + 20 * H, 1_500_000, 500_000, session),
    )
    # last month's work counts toward payback only
    old = reg.start_stage("m", "gate")
    reg.execute(
        "UPDATE stage_runs SET started=?, ended=? WHERE id=?", (start - 4 * H, start - 2 * H, old)
    )
    rates = Scoreboard(hourly_rate=1.0, price_per_million_tokens=2.0, hardware_cost=100.0)
    board = compute(reg, rates, now=now)
    assert board.train_hours == 8 and board.serve_hours == 10
    assert board.idle_hours == 82
    assert board.tokens_served == 2_000_000
    assert board.rental_equivalent == 18 and board.displaced_spend == 4
    assert board.value_to_date == 18 + 4 + 2
    assert board.payback == pytest.approx(0.24)
    text = render(board, rates)
    assert "2026-12" in text and "24.0%" in text


def test_defaults():
    rates = Scoreboard()
    assert rates.hourly_rate == 0.76 and rates.hardware_cost == 6950
