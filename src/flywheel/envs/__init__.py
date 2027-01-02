"""Environments an RL model acts in.

Everything in this package imports only the standard library and itself, so a
training worker can load it under an interpreter without flywheel's
dependencies.
"""

from flywheel.envs.base import Environment, Turn, parse_action
from flywheel.envs.grid import Grid

ENVIRONMENTS: dict[str, type[Environment]] = {"grid": Grid}

__all__ = ["ENVIRONMENTS", "Environment", "Grid", "Turn", "parse_action"]
