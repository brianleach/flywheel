"""collect: import every source into one versioned dataset.

Rows whose input is in the eval set are dropped here, and duplicates (same
input) keep the first labeled copy.
"""

from collections import Counter

from flywheel.datasets import file_sha256, save_version
from flywheel.evalset import load_eval
from flywheel.sources import iter_source
from flywheel.stages import Context, recorded


@recorded("collect")
def collect(ctx: Context) -> dict:
    cfg, task = ctx.config, ctx.task
    eval_keys = load_eval(cfg, task).keys
    kept: dict[str, dict] = {}
    dropped = Counter()
    origins = Counter()
    for source in cfg.sources:
        for row, origin in iter_source(source, cfg, task):
            if row is None:
                dropped["invalid"] += 1
                continue
            key = task.key(row)
            if key in eval_keys:
                dropped["eval_overlap"] += 1
                continue
            origins[origin] += 1
            if key in kept:
                dropped["duplicate"] += 1
                if task.is_labeled(row) and not task.is_labeled(kept[key]):
                    kept[key] = row
                continue
            kept[key] = row
    rows = list(kept.values())
    if not rows:
        raise ValueError("collect found no usable rows")
    manifest = {
        "model": cfg.name,
        "task": task.name,
        "sources": [
            {"origin": o, "rows": n, "sha256": file_sha256(o)} for o, n in sorted(origins.items())
        ],
        "dropped": dict(dropped),
        "labeled": sum(task.is_labeled(r) for r in rows),
        "eval": str(cfg.eval.path),
    }
    digest, path, created = save_version(cfg.data_dir, "collected", rows, manifest)
    ctx.registry.add_dataset(cfg.name, "collected", digest, path, len(rows))
    ctx.log(
        f"collect: {len(rows)} rows ({manifest['labeled']} labeled) -> {digest}"
        f"{'' if created else ' (unchanged)'}; dropped {dict(dropped) or 'none'}"
    )
    return {"dataset": digest, "rows": len(rows), "created": created, "dropped": dict(dropped)}
