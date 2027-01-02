"""The `flywheel` command."""

import os
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from flywheel.config import load_config

app = typer.Typer(no_args_is_help=True, add_completion=False)

ConfigOpt = Annotated[Path, typer.Option("--config", "-c", exists=True, dir_okay=False)]


@app.callback()
def main() -> None:
    from flywheel.stages import exit_on_sigterm

    exit_on_sigterm()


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
def run(
    config: ConfigOpt,
    stage: Annotated[Stage, typer.Option("--stage")] = Stage.all,
    seconds: Annotated[
        float | None, typer.Option("--for", help="serve: stop after this many seconds")
    ] = None,
) -> None:
    """Run one stage, or every stage in order."""
    from flywheel.pipeline import run_stages

    run_stages(_context(config), stage.value, serve_seconds=seconds)


@app.command()
def night(
    configs: Annotated[list[Path], typer.Option("--config", "-c", exists=True, dir_okay=False)],
    capture: Annotated[
        bool,
        typer.Option("--capture", help="Log requests on every config's serve port meanwhile"),
    ] = False,
) -> None:
    """Run every stage for each config in order, one GPU job at a time. A
    failing model does not stop the ones after it; the exit code reports it."""
    from flywheel.pipeline import run_stages

    failed = []
    contexts = {}
    for config in configs:
        try:
            contexts[config] = _context(config)
        except Exception as e:
            typer.echo(f"night: {config} failed: {e!r}")
            failed.append(config)
    captured = [ctx.config for ctx in contexts.values()] if capture else []
    for config, ctx in contexts.items():
        typer.echo(f"night: {config}")
        try:
            run_stages(ctx, "all", capture=captured)
        except Exception as e:
            typer.echo(f"night: {config} failed: {e!r}")
            failed.append(config)
    if failed:
        raise typer.Exit(1)


@app.command()
def drain(
    configs: Annotated[list[Path], typer.Option("--config", "-c", exists=True, dir_okay=False)],
    quiet_minutes: Annotated[
        float,
        typer.Option("--quiet-minutes", help="Skip when real traffic arrived in this many minutes"),
    ] = 15.0,
    check: Annotated[
        bool,
        typer.Option("--check", help="Exit 0 if traffic is quiet, 1 if recent; run no stages"),
    ] = False,
) -> None:
    """Drain configs while served traffic is quiet, pausing at stage boundaries."""
    from flywheel.activity import traffic_recent
    from flywheel.pipeline import drain as run_drain
    from flywheel.stages import Context

    loaded = [load_config(config) for config in configs]
    if check:
        if traffic_recent(loaded, quiet_minutes * 60):
            typer.echo(f"drain: traffic within {quiet_minutes:g} min")
            raise typer.Exit(1)
        typer.echo(f"drain: quiet for {quiet_minutes:g} min")
        return
    ctxs = [Context.from_config(cfg, log=typer.echo) for cfg in loaded]
    failed = run_drain(ctxs, quiet_minutes * 60, log=typer.echo)
    if failed:
        raise typer.Exit(1)


@app.command()
def capture(
    configs: Annotated[list[Path], typer.Option("--config", "-c", exists=True, dir_okay=False)],
) -> None:
    """Log requests on the serve ports without loading a model, for a daytime drain."""
    from flywheel.capture import run_capture

    run_capture([load_config(config) for config in configs], log=typer.echo)


@app.command()
def stop(config: ConfigOpt) -> None:
    """Stop this model's server (sends SIGTERM to `run --stage serve`)."""
    from flywheel.stages.serve import stop_serving

    typer.echo("stopping" if stop_serving(_context(config)) else "not serving")


@app.command()
def promote(
    run_id: Annotated[str, typer.Argument(help="Training run id from the gate output")],
    config: ConfigOpt,
    approve: Annotated[bool, typer.Option("--approve", help="Make the run champion")] = False,
    reject: Annotated[bool, typer.Option("--reject", help="Record a decline")] = False,
    note: Annotated[str, typer.Option("--note")] = "",
) -> None:
    """Promote a gated run to champion. Needs --approve."""
    from flywheel.stages.gate import promote as do_promote

    ctx = _context(config)
    if approve == reject:
        for d in ctx.registry.decisions(ctx.config.name, run_id):
            typer.echo(
                f"{d['action']:>16}  candidate {d['candidate_score']:.4f}  "
                f"champion {d['champion']} {d['champion_score']:.4f}  {d['note'] or ''}"
            )
        typer.echo("Pass exactly one of --approve or --reject.")
        raise typer.Exit(1)
    try:
        outcome = do_promote(ctx, run_id, approve=approve, note=note)
    except PermissionError as e:
        typer.echo(str(e))
        raise typer.Exit(1) from e
    typer.echo(outcome)


@app.command()
def compare(
    run_id: Annotated[str, typer.Argument(help="Run to compare")],
    config: ConfigOpt,
    against: Annotated[
        str | None, typer.Option("--against", help="Ref to compare with (default: champion)")
    ] = None,
) -> None:
    """Compare two refs on the eval set and write the side-by-side report.
    Records no decision; uses cached answers where they exist."""
    from flywheel.evalset import load_eval
    from flywheel.stages.gate import compare_refs

    ctx = _context(config)
    champion = against or ctx.registry.champion(ctx.config.name)
    result, report = compare_refs(ctx, run_id, champion, load_eval(ctx.config, ctx.task))
    typer.echo(f"{run_id} {result.candidate:.4f} vs {champion} {result.champion:.4f}")
    typer.echo(result.summary())
    typer.echo(f"report: {report}")


@app.command()
def rollback(
    config: ConfigOpt,
    note: Annotated[str, typer.Option("--note")] = "",
) -> None:
    """Make the previous champion current again."""
    from flywheel.stages.gate import rollback as do_rollback

    try:
        typer.echo(do_rollback(_context(config), note=note))
    except PermissionError as e:
        typer.echo(str(e))
        raise typer.Exit(1) from e


@app.command()
def history(config: ConfigOpt) -> None:
    """One line per training run: data, train hours, gate result and decision."""
    from flywheel import history as hist

    ctx = _context(config)
    typer.echo(hist.render(hist.cycles(ctx.registry, ctx.config.name)))


@app.command()
def status(config: ConfigOpt) -> None:
    """Champion, recent runs and gate decisions."""
    ctx = _context(config)
    name, reg = ctx.config.name, ctx.registry
    typer.echo(f"champion: {reg.champion(name)}")
    for r in reg.query("SELECT * FROM runs WHERE model=? ORDER BY created DESC LIMIT 5", (name,)):
        typer.echo(f"run {r['id']}  {r['status']}  dataset {r['dataset']}")
    for d in reg.decisions(name)[-5:]:
        typer.echo(f"gate {d['run']} vs {d['champion']}: {d['action']}")


@app.command()
def scoreboard(config: ConfigOpt) -> None:
    """Month-to-date train, serve and idle hours, and payback progress."""
    from flywheel import scoreboard as board

    ctx = _context(config)
    rates = ctx.config.scoreboard
    typer.echo(board.render(board.compute(ctx.registry, rates), rates))


@app.command()
def ui(
    configs: Annotated[list[Path], typer.Option("--config", "-c")],
    port: Annotated[int, typer.Option("--port", min=1, max=65535)] = 8700,
    timers: Annotated[
        list[str] | None,
        typer.Option("--timer", help="systemd user timer that runs these configs, for Up next"),
    ] = None,
    public_host: Annotated[
        str | None,
        typer.Option("--public-host", help="name a tunnel gives the page; needs --token-env"),
    ] = None,
    token_env: Annotated[
        str | None,
        typer.Option("--token-env", help="environment variable that holds the login token"),
    ] = None,
) -> None:
    """Show jobs and progress on a read-only page, local unless given a login."""
    from flywheel.ui.host import timer_unit
    from flywheel.ui.login import Login
    from flywheel.ui.server import HOST, Server
    from flywheel.ui.snapshot import Monitor

    if (public_host is None) != (token_env is None):
        raise typer.BadParameter("--public-host and --token-env go together")
    try:
        monitor = Monitor(configs, [timer_unit(t) for t in timers or []])
        login = Login(public_host, os.environ.get(token_env, "")) if public_host else None
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    try:
        server = Server(port, monitor, login)
    except OSError as e:
        typer.echo(f"cannot listen on {HOST}:{port}: {e.strerror}")
        raise typer.Exit(1) from e
    typer.echo(f"ui: http://{HOST}:{port}/ (read-only, Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


@app.command()
def replay(
    questions: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="JSONL rows")],
    config: ConfigOpt,
    count: Annotated[int, typer.Option("--count", help="Questions to send")] = 50,
) -> None:
    """Send questions through the running serve proxy, as users would."""
    from flywheel.replay import replay as do_replay

    typer.echo(f"sent {do_replay(_context(config), questions, count)}")


@app.command()
def doctor(config: ConfigOpt) -> None:
    """Check what this config needs from this machine."""
    from flywheel.doctor import checks

    results = checks(load_config(config))
    for ok, message in results:
        typer.echo(f"{'ok ' if ok else 'FIX'}  {message}")
    if not all(ok for ok, _ in results):
        raise typer.Exit(1)


@app.command("rl-check")
def rl_check(
    config: ConfigOpt,
    groups: Annotated[int, typer.Option("--groups", min=2, help="Training seeds to play")] = 200,
) -> None:
    """Task rl-env: check that the reward can teach anything, before training.
    Plays a random and a scripted player. Needs no model and no GPU."""
    from flywheel.rl import check_reward, make_environment, training_seeds

    cfg = load_config(config)
    if cfg.rl is None:
        raise typer.BadParameter(f"{config} has no rl section")
    seeds = training_seeds(cfg, groups)
    check = check_reward(make_environment(cfg), seeds, cfg.rl.group_size, cfg.rl.max_no_signal)
    typer.echo(check.render())
    problems = check.problems()
    for problem in problems:
        typer.echo(f"FIX  {problem}")
    if problems:
        raise typer.Exit(1)
    typer.echo("ok   the reward separates good play from random play")


@app.command("rl-signal")
def rl_signal(
    config: ConfigOpt,
    ref: Annotated[
        str | None, typer.Option("--ref", help="Model to sample (default: champion)")
    ] = None,
    groups: Annotated[int, typer.Option("--groups", min=1, help="Training rows to ask")] = 40,
    samples: Annotated[int, typer.Option("--samples", min=2, help="Answers to each row")] = 8,
    temperature: Annotated[float, typer.Option("--temperature", min=0.01)] = 1.0,
    reason: Annotated[
        bool, typer.Option("--reason", help="Ask for a short reason before the answer")
    ] = False,
    by: Annotated[
        str | None, typer.Option("--by", help="Row field to report on separately, such as kind")
    ] = None,
    max_no_signal: Annotated[float, typer.Option("--max-no-signal", min=0, max=1)] = 0.5,
) -> None:
    """Ask a model each training row several times and score the answers, to see
    whether RL has anything to learn from. Needs a GPU; trains nothing."""
    from flywheel.rl_signal import Sampling, check_signal

    ctx = _context(config)
    sampling = Sampling(groups, samples, temperature, reason, by)
    check = check_signal(ctx, ref or ctx.registry.champion(ctx.config.name), sampling)
    typer.echo(check.render())
    problems = check.problems(max_no_signal)
    for problem in problems:
        typer.echo(f"FIX  {problem}")
    if problems:
        raise typer.Exit(1)
    typer.echo("ok   answers to the same row differ in score, so RL has something to compare")


@app.command()
def init(
    name: Annotated[str, typer.Argument(help="Model name: lowercase letters, digits, - and _")],
    backend: Annotated[str, typer.Option(help="torch, cuda or mlx")] = "torch",
    base_model: Annotated[str, typer.Option(help="Hugging Face model id")] = ("Qwen/Qwen3-0.6B"),
    directory: Annotated[
        Path | None,
        typer.Option(
            "--dir", help="Project root to write configs/ under (default: current directory)"
        ),
    ] = None,
) -> None:
    """Write a commented starter config to configs/<name>.yaml."""
    from flywheel.starter import write_starter

    base = directory if directory is not None else Path.cwd()
    try:
        path = write_starter(base / "configs", name, backend, base_model)
    except FileExistsError as e:
        typer.echo(str(e))
        raise typer.Exit(1) from e
    typer.echo(f"wrote {path}; put rows in data-in/{name}/, then: flywheel doctor -c {path}")


@app.command()
def version() -> None:
    """Print the flywheel version."""
    from flywheel import __version__

    typer.echo(__version__)
