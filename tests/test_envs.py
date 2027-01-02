import subprocess
import sys
from pathlib import Path

import pytest

import flywheel
from flywheel.envs import ENVIRONMENTS, Grid, parse_action
from flywheel.envs.grid import MAX_TURNS, MIN_DISTANCE, RULES

SEED_0 = """. . # . . .
. . . # . .
# . . . # .
. . . . . .
G # @ . . #
. # . . # .
Turns left: 12"""


@pytest.fixture
def grid():
    env = Grid()
    env.reset(0)  # four moves: up, left, left, down
    return env


def replay(seed, replies):
    env = Grid()
    seen = [env.reset(seed)]
    for reply in replies:
        turn = env.step(reply)
        seen.append(turn.observation)
        if turn.done:
            break
    return seen, env.reward()


def test_a_seed_always_gives_the_same_level():
    # Cached scores and held-out seeds mean nothing if a level changes.
    assert Grid().reset(0) == f"{RULES}\n\n{SEED_0}"


def test_the_same_seed_and_replies_give_the_same_episode():
    replies = ["left", "up", "nonsense", "down", "right"] * 3
    assert replay(7, replies) == replay(7, replies)


def test_an_earlier_episode_does_not_affect_the_next(grid):
    grid.step("up")
    assert grid.reset(3) == Grid().reset(3)


def test_seeds_give_different_levels():
    assert len({Grid().reset(seed) for seed in range(500)}) == 500


def test_every_level_can_be_won_in_time_and_takes_several_turns():
    env = Grid()
    for seed in range(500):
        env.reset(seed)
        turns, done = 0, False
        while not done:
            done = env.step(env.good_action()).done
            turns += 1
        assert env.reward() == 1.0
        assert MIN_DISTANCE <= turns <= MAX_TURNS


def test_partial_credit_grows_on_the_way_and_stays_below_a_win(grid):
    rewards = [grid.reward()]
    for move in ("up", "left", "left", "down"):
        turn = grid.step(move)
        rewards.append(grid.reward())
    assert rewards == [0.0, 0.125, 0.25, 0.375, 1.0]
    assert turn.done


def test_walking_back_and_forth_earns_nothing(grid):
    for _ in range(MAX_TURNS // 2):
        grid.step("up")
        turn = grid.step("down")
    assert turn.done and grid.reward() == 0.0


def test_ending_farther_away_is_not_negative(grid):
    grid.step("right")
    assert grid.reward() == 0.0


@pytest.mark.parametrize("reply", ["left", "", "I am not sure", "up or down"])
def test_a_wall_or_an_unclear_reply_uses_up_the_turn(grid, reply):
    here = grid.at
    turn = grid.step(reply)
    assert grid.at == here and not turn.done
    assert "Turns left: 11" in turn.observation
    assert not turn.observation.startswith(".")  # says what went wrong


def test_a_finished_episode_refuses_another_move(grid):
    for move in ("up", "left", "left", "down"):
        grid.step(move)
    with pytest.raises(ValueError, match="over"):
        grid.step("up")


@pytest.mark.parametrize(
    ("reply", "action"),
    [
        ("left", "left"),
        (" Left.\n", "left"),
        ("I go left, left again", "left"),
        ("left, not right", None),
        ("upward", None),
        ("", None),
    ],
)
def test_parse_action(reply, action):
    assert parse_action(reply, Grid.actions) == action


def test_environments_need_only_the_standard_library():
    # A training worker loads them under an interpreter without flywheel's
    # dependencies. -S leaves site-packages out, so any other import fails.
    src = Path(flywheel.__file__).parent.parent
    code = f"import sys; sys.path.insert(0, {str(src)!r}); import flywheel.envs"
    subprocess.run([sys.executable, "-S", "-c", code], check=True)


def test_environments_are_registered_under_their_own_name():
    assert all(env.name == name for name, env in ENVIRONMENTS.items())
