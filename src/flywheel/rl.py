"""Playing an RL model's environment: the seeds it may train on, and a check
of the reward that needs no model and no GPU."""

import random
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from statistics import fmean

from flywheel.config import Config
from flywheel.envs import ENVIRONMENTS, Environment
from flywheel.policy import require_allowed
from flywheel.stats import TIE, Comparison, compare

Player = Callable[[Environment, str], str]
"""Given the environment and its last observation, the next reply."""


class SeedLeak(RuntimeError):
    pass


def make_environment(config: Config) -> Environment:
    rl = config.rl
    if rl.base_url is not None:
        # Checked here as well as in the config, which may have been assembled in code.
        require_allowed(config.data_policy, rl.base_url, "environment")
        raise NotImplementedError("environments behind a URL are not built (docs/rl-plan.md, R4)")
    return ENVIRONMENTS[rl.environment]()


def training_seeds(config: Config, limit: int | None = None) -> list[int]:
    """The seeds to play for training, or the first `limit` of them. Refuses
    held-out seeds, whatever the config validation let through."""
    train, held_out = config.rl.train_seeds.seeds(), config.rl.eval_seeds.seeds()
    if leaked := [s for s in train if s in held_out]:
        raise SeedLeak(f"{len(leaked)} held-out seeds are in the training seeds; refusing to play")
    return list(train[:limit])


def play(env: Environment, seed: int, player: Player) -> float:
    """One episode; returns its reward."""
    observation, done = env.reset(seed), False
    while not done:
        turn = env.step(player(env, observation))
        observation, done = turn.observation, turn.done
    return env.reward()


def random_player(seed: int, episode: int) -> Player:
    rng = random.Random(f"{seed}/{episode}")
    return lambda env, _: rng.choice(env.actions)


def good_player(env: Environment, _: str) -> str:
    return env.good_action()


@dataclass
class RewardCheck:
    groups: list[list[float]]
    """Per seed, the rewards of the random player's episodes."""
    good: list[float]
    """Per seed, the good player's reward."""
    versus: Comparison
    """The good player against the random one, paired by seed."""
    max_no_signal: float

    @property
    def no_signal(self) -> float:
        """Share of groups whose episodes all earned the same."""
        return fmean(max(g) - min(g) <= TIE for g in self.groups)

    @property
    def variance(self) -> float:
        """Mean variance of the reward within a group."""
        return fmean(fmean((r - fmean(g)) ** 2 for r in g) for g in self.groups)

    def problems(self) -> list[str]:
        found = []
        if self.versus.low <= 0:
            found.append("the good player does not clearly beat the random one")
        if self.no_signal > self.max_no_signal:
            found.append(
                f"{self.no_signal:.0%} of groups have no spread in reward "
                f"(rl.max_no_signal is {self.max_no_signal:.0%}), so GRPO would learn little"
            )
        return found

    def render(self) -> str:
        v = self.versus
        return "\n".join(
            [
                f"{len(self.groups)} training seeds, {len(self.groups[0])} random episodes each",
                f"random player: mean reward {v.champion:.3f}",
                f"good player:   mean reward {v.candidate:.3f}, "
                f"{v.delta:+.3f} with a 95% interval of [{v.low:+.3f}, {v.high:+.3f}]",
                f"variance within a group: {self.variance:.4f}",
                f"groups with no signal: {self.no_signal:.1%}",
            ]
        )


def check_reward(
    env: Environment, seeds: Iterable[int], group_size: int, max_no_signal: float
) -> RewardCheck:
    """Whether this reward can teach anything: a good player must earn more than
    a random one, and random episodes from one seed must earn different rewards.

    The random player stands in for an untrained model. A real one may repeat
    itself and spread less, so passing is needed but does not promise signal.
    """
    groups, good = [], []
    for seed in seeds:
        groups.append([play(env, seed, random_player(seed, i)) for i in range(group_size)])
        good.append(play(env, seed, good_player))
    versus = compare(good, [fmean(g) for g in groups], margin=0.0)
    return RewardCheck(groups, good, versus, max_no_signal)
