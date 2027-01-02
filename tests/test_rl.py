import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

from flywheel import rl
from flywheel.cli import app
from flywheel.config import SeedRange, load_config
from flywheel.envs import Environment, Grid, Turn
from flywheel.policy import PolicyViolation
from flywheel.rl import check_reward, make_environment, play, training_seeds
from flywheel.stages.train import run_id

RL_GRID = Path(__file__).parent.parent / "configs" / "rl-grid.yaml"
REMOTE = "https://env.example.com"


@pytest.fixture
def make_rl(tmp_path):
    """The rl-grid config in tmp_path, with changes to its rl section or the top level."""

    def make(top=None, **changes):
        raw = yaml.safe_load(RL_GRID.read_text())
        raw["rl"].update(changes)
        raw.update(top or {})
        path = tmp_path / "configs" / "rl-grid.yaml"
        path.parent.mkdir(exist_ok=True)
        path.write_text(yaml.safe_dump(raw))
        return load_config(path)

    return make


class Flat(Environment):
    """One turn, and every episode earns the same."""

    name = "flat"
    actions = ("a", "b")

    def reset(self, seed):
        return "a or b"

    def step(self, reply):
        self.last = reply
        return Turn("", True)

    def reward(self):
        return 0.5

    def good_action(self):
        return "a"


class Unfair(Flat):
    """Pays for a move that the good player does not make."""

    def reward(self):
        return float(self.last == "b")


# config


def test_the_committed_config_loads_without_eval_or_sources():
    cfg = load_config(RL_GRID)
    assert cfg.task == "rl-env" and cfg.eval is None and cfg.sources == []


@pytest.mark.parametrize(
    "held_out",
    [
        {"start": 1999, "count": 1},  # the last training seed
        {"start": 0, "count": 1},
        {"start": 500, "count": 10},
        {"start": 0, "count": 5000},
    ],
)
def test_overlapping_seeds_are_refused(make_rl, held_out):
    with pytest.raises(ValidationError, match="overlap"):
        make_rl(eval_seeds=held_out)


def test_seed_ranges_may_touch(make_rl):
    assert make_rl(eval_seeds={"start": 2000, "count": 10}).rl.eval_seeds.start == 2000


@pytest.mark.parametrize(
    "change",
    [
        {"group_size": 1},
        {"environment": "chess"},
        {"train_seeds": {"start": 0, "count": 0}},
        {"train_seeds": {"start": -1, "count": 5}},
        {"max_no_signal": 1.0},
        {"gruop_size": 8},
    ],
)
def test_bad_rl_settings_are_refused(make_rl, change):
    with pytest.raises(ValidationError):
        make_rl(**change)


@pytest.mark.parametrize(
    "top",
    [
        {"rl": None},
        {"eval": {"path": "eval.jsonl"}},
        {"sources": [{"type": "traffic"}]},
    ],
)
def test_an_rl_config_takes_its_rows_from_seeds_only(make_rl, top):
    with pytest.raises(ValidationError, match="rl-env"):
        make_rl(top=top)


def test_supervised_configs_still_need_eval_and_refuse_rl(make_config):
    with pytest.raises(ValidationError, match="needs eval"):
        make_config(eval=None)
    seeds = {"start": 0, "count": 1}
    section = {
        "environment": "grid",
        "train_seeds": seeds,
        "eval_seeds": {"start": 1, "count": 1},
    }
    with pytest.raises(ValidationError, match="does not use rl"):
        make_config(rl=section)


def test_supervised_run_ids_are_unchanged(make_config, monkeypatch):
    # The id this config had before the rl section existed. A change here makes
    # every finished run look untrained.
    for var in ("FLYWHEEL_BACKEND", "FLYWHEEL_PYTHON"):
        monkeypatch.delenv(var, raising=False)
    assert run_id(SimpleNamespace(config=make_config()), "abc", None) == "smoke-7781d18784"


# data policy


def test_local_only_refuses_a_remote_environment_in_the_config(make_rl):
    with pytest.raises((PolicyViolation, ValidationError), match="environment"):
        make_rl(base_url=REMOTE)


def test_local_only_refuses_a_remote_environment_when_it_is_built(make_rl):
    cfg = make_rl()
    cfg.rl.base_url = REMOTE  # assembled in code, so the config check never saw it
    with pytest.raises(PolicyViolation, match="environment"):
        make_environment(cfg)


@pytest.mark.parametrize(
    ("top", "url"),
    [({}, "http://127.0.0.1:8001"), ({"data_policy": "allow-remote"}, REMOTE)],
)
def test_an_allowed_environment_server_says_it_is_not_built(make_rl, top, url):
    cfg = make_rl(top=top, base_url=url)
    with pytest.raises(NotImplementedError, match="R4"):
        make_environment(cfg)


def test_a_built_in_environment_needs_no_policy_check(make_rl, monkeypatch):
    monkeypatch.setattr(rl, "require_allowed", lambda *_: pytest.fail("no URL to check"))
    assert isinstance(make_environment(make_rl()), Grid)


# seeds


def test_training_seeds_come_from_the_training_range(make_rl):
    cfg = make_rl(train_seeds={"start": 10, "count": 5})
    assert training_seeds(cfg) == [10, 11, 12, 13, 14]
    assert training_seeds(cfg, 2) == [10, 11]
    assert training_seeds(cfg, 99) == [10, 11, 12, 13, 14]


def test_a_held_out_seed_cannot_be_played_for_training(make_rl):
    cfg = make_rl(train_seeds={"start": 0, "count": 10})
    cfg.rl.eval_seeds = SeedRange(start=9, count=5)  # past the config check
    with pytest.raises(rl.SeedLeak, match="1 held-out"):
        training_seeds(cfg, 2)  # even when the seeds asked for are clean


# the reward check


def test_play_returns_the_episode_reward():
    assert play(Grid(), 0, rl.good_player) == 1.0
    assert play(Grid(), 0, lambda env, observation: "no move") == 0.0


def test_random_episodes_repeat_but_differ_within_a_group():
    def group():
        return [play(Grid(), 3, rl.random_player(3, i)) for i in range(8)]

    assert group() == group()
    assert len(set(group())) > 1


def test_the_grid_reward_can_teach():
    check = check_reward(Grid(), range(50), group_size=8, max_no_signal=0.5)
    assert check.problems() == []
    assert check.versus.candidate == 1.0 and check.versus.champion < 0.3
    assert check.variance > 0 and check.no_signal < 0.2


def test_a_reward_with_no_spread_is_reported():
    check = check_reward(Flat(), range(10), group_size=4, max_no_signal=0.5)
    assert check.no_signal == 1.0 and check.variance == 0.0
    problems = " ".join(check.problems())
    assert "100% of groups have no spread" in problems
    assert "does not clearly beat" in problems


def test_a_reward_that_pays_the_wrong_play_is_reported():
    check = check_reward(Unfair(), range(20), group_size=8, max_no_signal=0.5)
    assert check.no_signal < 0.5
    assert check.problems() == ["the good player does not clearly beat the random one"]


# the command


def test_rl_check_passes_on_the_committed_config():
    result = CliRunner().invoke(app, ["rl-check", "-c", str(RL_GRID), "--groups", "50"])
    assert result.exit_code == 0, result.output
    assert "50 training seeds, 8 random episodes each" in result.stdout
    assert "groups with no signal" in result.stdout


def test_rl_check_fails_on_a_reward_that_teaches_nothing(monkeypatch):
    monkeypatch.setattr(rl, "make_environment", lambda cfg: Flat())
    result = CliRunner().invoke(app, ["rl-check", "-c", str(RL_GRID), "--groups", "5"])
    assert result.exit_code == 1
    assert "FIX" in result.stdout


def test_rl_check_needs_an_rl_config(make_config):
    path = make_config().root / "configs" / "smoke.yaml"
    result = CliRunner().invoke(app, ["rl-check", "-c", str(path)])
    assert result.exit_code == 2


def test_the_stages_refuse_an_rl_config(tmp_path):
    (tmp_path / "configs").mkdir()
    path = shutil.copy(RL_GRID, tmp_path / "configs")
    result = CliRunner().invoke(app, ["run", "-c", str(path), "--stage", "all"])
    assert isinstance(result.exception, NotImplementedError)
    assert "rl-check" in str(result.exception)
    assert not (tmp_path / "data").exists() and not (tmp_path / "artifacts").exists()
