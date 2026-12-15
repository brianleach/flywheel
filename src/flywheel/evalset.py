"""The held-out eval sets: the fixed eval file, and the slice of traffic that
collect holds out when `traffic_eval` is set. Neither enters training."""

import random
from dataclasses import dataclass

from flywheel.config import Config
from flywheel.datasets import content_hash, load_version, read_jsonl
from flywheel.registry import Registry
from flywheel.tasks.base import Task


@dataclass
class EvalSet:
    rows: list[dict]
    hash: str
    keys: set[str]


def load_eval(config: Config, task: Task) -> EvalSet:
    rows = []
    for raw in read_jsonl(config.eval.path):
        row = task.normalize(raw)
        if row is None:
            raise ValueError(f"{config.eval.path}: a row is not a valid {task.name} row")
        if config.eval.metric not in {"judge", "command"} and not task.is_labeled(row):
            raise ValueError(f"{config.eval.path}: eval rows need a reference answer")
        rows.append(row)
        if config.eval.limit and len(rows) >= config.eval.limit:
            break
    if not rows:
        raise ValueError(f"{config.eval.path}: empty eval set")
    if config.eval.sample and config.eval.sample < len(rows):
        rows = sorted(rows, key=task.key)
        rows = random.Random(config.eval.seed).sample(rows, config.eval.sample)
    return EvalSet(rows=rows, hash=content_hash(rows), keys={task.key(r) for r in rows})


def held_out_traffic(config: Config, registry: Registry) -> list[dict]:
    latest = registry.latest_dataset(config.name, "traffic-eval")
    return load_version(latest["path"]) if latest else []


def load_traffic_eval(config: Config, task: Task, registry: Registry) -> EvalSet:
    rows = sorted(held_out_traffic(config, registry), key=task.key)
    return EvalSet(rows=rows, hash=content_hash(rows), keys={task.key(r) for r in rows})


def held_out_keys(config: Config, task: Task, registry: Registry) -> set[str]:
    """Every key that must stay out of training: collect drops them, train refuses them."""
    traffic = held_out_traffic(config, registry)
    return load_eval(config, task).keys | {task.key(r) for r in traffic}


def in_traffic_fraction(key: str, fraction: float) -> bool:
    """Membership from the key alone, so a prompt is held out the first time it
    is seen or never: a row the champion trained on cannot become eval."""
    return int(key[:8], 16) / 16**8 < fraction
