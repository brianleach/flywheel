"""The `flywheel` command."""

from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(no_args_is_help=True, add_completion=False)


class Stage(StrEnum):
    all = "all"
    collect = "collect"
    label = "label"
    train = "train"
    gate = "gate"
    serve = "serve"


@app.command()
def run(
    config: Annotated[Path, typer.Option("--config", "-c", exists=True, dir_okay=False)],
    stage: Annotated[Stage, typer.Option("--stage")] = Stage.all,
) -> None:
    """Run one stage, or every stage in order."""
    typer.echo(f"{stage} for {config}: not built yet")
    raise typer.Exit(1)


@app.command()
def version() -> None:
    """Print the flywheel version."""
    from flywheel import __version__

    typer.echo(__version__)
