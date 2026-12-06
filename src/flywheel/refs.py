"""A ref names a model the loop can serve: `base`, or a training run id."""

from pathlib import Path

from flywheel.backends import get_backend
from flywheel.registry import BASE
from flywheel.stages import Context


def adapter_for(ctx: Context, ref: str) -> Path | None:
    if ref == BASE:
        return None
    run = ctx.registry.get_run(ref)
    if run is None or run["status"] != "succeeded":
        raise ValueError(f"{ref} is not a finished run of {ctx.config.name}")
    return get_backend(ctx.config).adapter_path(Path(run["path"]))
