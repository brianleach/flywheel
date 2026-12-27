"""Cover the hour and day branches of `duration`."""

from flywheel.ui.page import duration


def test_duration_renders_hours_and_minutes():
    assert duration(7260) == "2 h 1 min"


def test_duration_switches_to_days_at_48_hours():
    assert duration(172800) == "2 days 0 h"
    assert duration(180000) == "2 days 2 h"


def test_progress_without_a_total_lists_the_step_number():
    from types import SimpleNamespace

    from flywheel.ui.page import progress

    r = SimpleNamespace(
        progress=SimpleNamespace(step=7, total=0, stalled=False, left=90, written=1000.0)
    )

    bar, pairs = progress(r, 1030.0, "m0-now-0")

    assert bar == ""
    assert pairs == [
        ("Step", "7"),
        ("Time left", "about 1 min"),
        ("Last progress", "30 s ago"),
    ]
