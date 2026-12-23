"""Stage order for `flywheel run` and the daytime drain."""

import time
from collections.abc import Callable, Sequence

from flywheel.activity import traffic_recent
from flywheel.capture import capturing
from flywheel.config import Config
from flywheel.stages import Context
from flywheel.stages.collect import collect
from flywheel.stages.gate import gate
from flywheel.stages.label import label
from flywheel.stages.serve import serve
from flywheel.stages.train import train

ORDER = ["collect", "label", "train", "gate", "serve"]


def run_stages(
    ctx: Context,
    stage: str,
    serve_seconds: float | None = None,
    capture: Sequence[Config] = (),
) -> None:
    if stage != "all":
        if stage == "serve":
            serve(ctx, seconds=serve_seconds)
        else:
            {"collect": collect, "label": label, "train": train, "gate": gate}[stage](ctx)
        return
    # The serve check binds the port the capture proxy holds, so capture ends first.
    with capturing(capture, ctx.log):
        collect(ctx)
        label(ctx)
        train(ctx)
        gate(ctx)
    # Inside `all`, serve only proves the champion answers through the proxy;
    # day serving is `--stage serve`.
    serve(ctx, check=True)


def drain(
    ctxs: list[Context],
    quiet_seconds: float,
    log: Callable[[str], None] = print,
    clock: Callable[[], float] = time.time,
) -> list[str]:
    """Run collect, label, train and gate while served traffic is quiet.

    Stops before the next stage or config when real traffic appears, so a
    later idle window resumes the rest. No serve check runs here: the
    daytime capture proxy owns the serve ports while this is running.
    """
    configs = [ctx.config for ctx in ctxs]

    def active() -> bool:
        return traffic_recent(configs, quiet_seconds, now=clock())

    if active():
        log(f"drain: traffic within {quiet_seconds / 60:g} min; skipping")
        return []
    failed = []
    for ctx in ctxs:
        log(f"drain: {ctx.config.name}")
        try:
            for name, run in (
                ("collect", collect),
                ("label", label),
                ("train", train),
                ("gate", gate),
            ):
                if active():
                    log(f"drain: traffic resumed; pausing before {ctx.config.name} {name}")
                    return failed
                run(ctx)
        except Exception as e:
            log(f"drain: {ctx.config.name} failed: {e!r}")
            failed.append(ctx.config.name)
    return failed
