"""train: fine-tune the base model on the latest labeled dataset.

The run id is a hash of the dataset, base model and train settings, so
running the stage again with nothing new is a no-op, and a run that stopped
part way resumes from its last checkpoint.
"""

import os
import random
import shutil

from flywheel import preflight
from flywheel.backends import get_backend
from flywheel.datasets import canonical, load_version, sha256_text, write_jsonl
from flywheel.evalset import held_out_keys
from flywheel.stages import Context, recorded


class EvalLeak(RuntimeError):
    pass


def run_id(ctx: Context, dataset: str) -> str:
    cfg = ctx.config
    settings = {
        "dataset": dataset,
        "base_model": cfg.base_model,
        "chat_template_kwargs": cfg.chat_template_kwargs,
        "train": cfg.train.model_dump(mode="json", exclude={"python", "env", "preflight"}),
    }
    return f"{cfg.name}-{sha256_text(canonical(settings))[:10]}"


def split(ctx: Context, rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """A seeded split; small datasets keep at least one validation row."""
    hp = ctx.config.train.hyperparameters
    rows = sorted(rows, key=ctx.task.key)
    random.Random(hp.seed).shuffle(rows)
    n_valid = max(1, round(len(rows) * hp.valid_fraction)) if len(rows) > 1 else 0
    return rows[n_valid:], rows[:n_valid]


@recorded("train")
def train(ctx: Context) -> dict:
    cfg, task, reg = ctx.config, ctx.task, ctx.registry
    labeled = reg.latest_dataset(cfg.name, "labeled")
    if labeled is None:
        raise RuntimeError("nothing labeled yet; run the label stage first")
    rows = load_version(labeled["path"])
    leaked = held_out_keys(cfg, task, reg) & {task.key(r) for r in rows}
    if leaked:
        raise EvalLeak(f"{len(leaked)} eval rows are in the training data; refusing to train")

    rid = run_id(ctx, labeled["hash"])
    existing = reg.get_run(rid)
    if existing is not None and existing["status"] == "succeeded":
        ctx.log(f"train: {rid} already trained")
        return {"run": rid, "skipped": True}

    if cfg.train.preflight:
        blocking, warnings = preflight.problems(cfg.root / "runs")
        for w in warnings:
            ctx.log(f"train: warning: {w}")
        if blocking:
            raise RuntimeError("train preflight: " + "; ".join(blocking))

    backend = get_backend(cfg)
    run_dir = cfg.artifacts_dir / "runs" / rid
    train_rows, valid_rows = split(ctx, rows)
    write_jsonl(run_dir / "data" / "train.jsonl", (task.training_example(r) for r in train_rows))
    write_jsonl(run_dir / "data" / "valid.jsonl", (task.training_example(r) for r in valid_rows))
    params = {
        "dataset": labeled["hash"],
        "base_model": cfg.base_model,
        "backend": backend.name,
        "train": cfg.train.model_dump(mode="json", exclude={"env"}),
        "train_rows": len(train_rows),
        "valid_rows": len(valid_rows),
    }
    reg.upsert_run(rid, cfg.name, labeled["hash"], backend.name, "running", run_dir, params)
    ctx.log(f"train: {rid} on {backend.name}, {len(train_rows)} rows -> {run_dir}")
    lock = cfg.runs_dir / "train.pid"
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text(f"{os.getpid()}\n")
    try:
        metrics = backend.train(run_dir, len(train_rows), ctx.log)
    except BaseException:
        reg.finish_run(rid, "failed", {})
        raise
    finally:
        lock.unlink(missing_ok=True)
    adapter = backend.adapter_path(run_dir)
    if not adapter.exists():
        reg.finish_run(rid, "failed", metrics)
        raise RuntimeError(f"{backend.name} finished without writing {adapter}")
    shutil.rmtree(run_dir / "data", ignore_errors=True)
    reg.finish_run(rid, "succeeded", metrics)
    ctx.log(f"train: {rid} done {metrics}")
    return {"run": rid, "metrics": metrics}
