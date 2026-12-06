"""The `flywheel` command."""

from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from flywheel.config import load_config

app = typer.Typer(no_args_is_help=True, add_completion=False)

ConfigOpt = Annotated[Path, typer.Option("--config", "-c", exists=True, dir_okay=False)]


class Stage(StrEnum):
    all = "all"
    collect = "collect"
    label = "label"
    train = "train"
    gate = "gate"
    serve = "serve"


def _context(config: Path):
    from flywheel.stages import Context

    return Context.from_config(load_config(config), log=typer.echo)


@app.command()
def run(config: ConfigOpt, stage: Annotated[Stage, typer.Option("--stage")] = Stage.all) -> None:
    """Run one stage, or every stage in order."""
    from flywheel.pipeline import run_stages

    run_stages(_context(config), stage.value)


@app.command()
def version() -> None:
    """Print the flywheel version."""
    from flywheel import __version__

    typer.echo(__version__)
