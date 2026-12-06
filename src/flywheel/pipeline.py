"""Stage order for `flywheel run`."""

from flywheel.stages import Context
from flywheel.stages.collect import collect
from flywheel.stages.gate import gate
from flywheel.stages.label import label
from flywheel.stages.serve import serve
from flywheel.stages.train import train

ORDER = ["collect", "label", "train", "gate", "serve"]


def run_stages(ctx: Context, stage: str, serve_seconds: float | None = None) -> None:
    if stage != "all":
        if stage == "serve":
            serve(ctx, seconds=serve_seconds)
        else:
            {"collect": collect, "label": label, "train": train, "gate": gate}[stage](ctx)
        return
    collect(ctx)
    label(ctx)
    train(ctx)
    gate(ctx)
    # Inside `all`, serve only proves the champion answers through the proxy;
    # day serving is `--stage serve`.
    serve(ctx, check=True)
