"""The fixed held-out eval set."""

import random
from dataclasses import dataclass

from flywheel.config import Config
from flywheel.datasets import content_hash, read_jsonl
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
        if config.eval.metric != "judge" and not task.is_labeled(row):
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
