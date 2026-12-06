"""Stage order for `flywheel run`."""

from flywheel.stages import Context
from flywheel.stages.collect import collect
from flywheel.stages.label import label
from flywheel.stages.train import train

ORDER = ["collect", "label", "train"]


def run_stages(ctx: Context, stage: str) -> None:
    stages = {"collect": collect, "label": label, "train": train}
    names = ORDER if stage == "all" else [stage]
    for name in names:
        if name not in stages:
            raise NotImplementedError(f"stage {name} is not built yet")
        stages[name](ctx)
