"""Stages. Each takes a Context, is idempotent, and records its start and end
in the registry (the scoreboard's source for busy hours)."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import wraps

from flywheel.config import Config
from flywheel.registry import Registry
from flywheel.tasks import get_task
from flywheel.tasks.base import Task


@dataclass
class Context:
    config: Config
    registry: Registry
    task: Task
    log: Callable[[str], None] = print

    @classmethod
    def from_config(cls, config: Config, log: Callable[[str], None] = print) -> "Context":
        return cls(config, Registry(config.db_path), get_task(config.task), log)


def recorded(stage: str):
    def wrap(fn):
        @wraps(fn)
        def run(ctx: Context, *args, **kwargs):
            stage_id = ctx.registry.start_stage(ctx.config.name, stage)
            try:
                result = fn(ctx, *args, **kwargs)
            except BaseException as e:
                ctx.registry.end_stage(stage_id, "failed", {"error": repr(e)})
                raise
            ctx.registry.end_stage(
                stage_id, "succeeded", result if isinstance(result, dict) else {}
            )
            return result

        return run

    return wrap
