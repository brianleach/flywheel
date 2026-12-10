"""collect: import every source into one versioned dataset.

Rows whose input is in a held-out eval set are dropped here, and duplicates
(same input) keep the first labeled copy. With `traffic_eval` set, collect
also holds out a fraction of new traffic prompts as a second eval set, until
that set reaches its size.
"""

from collections import Counter

from flywheel.datasets import file_sha256, load_version, save_version
from flywheel.evalset import held_out_keys, held_out_traffic, in_traffic_fraction
from flywheel.sources import iter_source
from flywheel.stages import Context, recorded


def hold_out_traffic(ctx: Context, found: list[tuple]) -> tuple[list[dict], bool]:
    """The traffic eval set after this collect, and whether it grew. A prompt
    already in training, from a file or an earlier collect, is never held out."""
    cfg, task = ctx.config, ctx.task
    held = held_out_traffic(cfg, ctx.registry)
    if cfg.traffic_eval is None or len(held) >= cfg.traffic_eval.size:
        return held, False
    previous = ctx.registry.latest_dataset(cfg.name, "collected")
    trained = {task.key(r) for r in load_version(previous["path"])} if previous else set()
    trained |= {task.key(row) for row, _, traffic in found if row is not None and not traffic}
    keys = {task.key(r) for r in held}
    grew = False
    for row, _, traffic in found:
        if not traffic or row is None or len(held) >= cfg.traffic_eval.size:
            continue
        key = task.key(row)
        if key in keys or key in trained or not in_traffic_fraction(key, cfg.traffic_eval.fraction):
            continue
        held.append(row)
        keys.add(key)
        grew = True
    return held, grew


@recorded("collect")
def collect(ctx: Context) -> dict:
    cfg, task = ctx.config, ctx.task
    found = [
        (row, origin, source.type == "traffic")
        for source in cfg.sources
        for row, origin in iter_source(source, cfg, task)
    ]
    held, grew = hold_out_traffic(ctx, found)
    if grew:
        digest, path, _ = save_version(
            cfg.data_dir,
            "traffic-eval",
            held,
            {"model": cfg.name, "fraction": cfg.traffic_eval.fraction},
        )
        ctx.registry.add_dataset(cfg.name, "traffic-eval", digest, path, len(held))
        ctx.log(f"collect: traffic eval set holds {len(held)} rows -> {digest}")
    eval_keys = held_out_keys(cfg, task, ctx.registry)
    kept: dict[str, dict] = {}
    dropped = Counter()
    origins = Counter()
    for row, origin, _ in found:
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
        "traffic_eval_rows": len(held),
    }
    digest, path, created = save_version(cfg.data_dir, "collected", rows, manifest)
    ctx.registry.add_dataset(cfg.name, "collected", digest, path, len(rows))
    ctx.log(
        f"collect: {len(rows)} rows ({manifest['labeled']} labeled) -> {digest}"
        f"{'' if created else ' (unchanged)'}; dropped {dict(dropped) or 'none'}"
    )
    return {"dataset": digest, "rows": len(rows), "created": created, "dropped": dict(dropped)}
