import pytest

from flywheel.stats import compare


def test_consistent_gain_has_an_interval_above_zero():
    champion = [0.2, 0.4, 0.5, 0.3, 0.6, 0.1, 0.4, 0.5]
    candidate = [c + 0.1 for c in champion]
    result = compare(candidate, champion, margin=0.01)
    assert result.delta == pytest.approx(0.1)
    assert result.low == pytest.approx(0.1) and result.high == pytest.approx(0.1)
    assert (result.wins, result.ties, result.losses) == (8, 0, 0)


def test_one_big_win_among_losses_is_not_significant():
    champion = [0.5] * 10
    candidate = [1.0] + [0.48] * 9
    result = compare(candidate, champion, margin=0.01)
    assert result.delta > 0.01
    assert result.low < 0.01 < result.high
    assert (result.wins, result.ties, result.losses) == (1, 0, 9)


def test_ties_are_counted():
    result = compare([0.5, 0.7, 0.2], [0.5, 0.6, 0.3], margin=0.01)
    assert (result.wins, result.ties, result.losses) == (1, 1, 1)


def test_rows_needed_grows_with_spread_and_shrinks_with_margin():
    champion = [0.5] * 20
    noisy = [0.5 + (0.3 if i % 2 else -0.2) for i in range(20)]
    calm = [0.5 + (0.06 if i % 2 else 0.04) for i in range(20)]
    assert compare(noisy, champion, 0.01).rows_needed > compare(calm, champion, 0.01).rows_needed
    assert compare(noisy, champion, 0.1).rows_needed < compare(noisy, champion, 0.01).rows_needed


def test_zero_margin_has_no_rows_needed():
    assert compare([0.6, 0.7], [0.5, 0.5], margin=0).rows_needed is None


def test_bootstrap_is_deterministic():
    a, b = [0.1, 0.9, 0.4, 0.6], [0.3, 0.5, 0.5, 0.2]
    assert compare(a, b, 0.01) == compare(a, b, 0.01)
