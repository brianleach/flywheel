import re
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class Turn:
    observation: str
    """What the model reads next."""
    done: bool


def parse_action(reply: str, actions: tuple[str, ...]) -> str | None:
    """The one action named in a model's reply. None when it names no action or
    several: guessing which one was meant would reward a vague answer."""
    words = re.findall(r"\w+", reply.lower())
    named = {a for a in actions if a in words}
    return named.pop() if len(named) == 1 else None


class Environment(ABC):
    """A game of several turns, played by text.

    The seed alone fixes the episode: the same seed and the same replies give
    the same observations and the same reward. GRPO compares episodes from one
    seed with each other, and the gate has two models play the same seeds, so
    neither means anything without that.
    """

    name: str
    actions: tuple[str, ...]
    """Lowercase words the model replies with."""

    @abstractmethod
    def reset(self, seed: int) -> str:
        """Start the episode for `seed`. Returns the rules and the first observation."""

    @abstractmethod
    def step(self, reply: str) -> Turn:
        """Play one reply. A reply that names no single action uses up the turn."""

    @abstractmethod
    def reward(self) -> float:
        """The episode's score from 0 to 1, from the state it is in now. Give
        partial credit: when every episode of a seed scores the same, GRPO has
        nothing to learn from."""

    @abstractmethod
    def good_action(self) -> str:
        """What a good player would do now. Only the reward check uses it."""
