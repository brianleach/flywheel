"""train: fine-tune on the latest labeled dataset.

The run id is a hash of the dataset, base model, train settings and, for a
warm start, the parent run, so running the stage again with nothing new is a
no-op, and a run that stopped part way resumes from its last checkpoint.

With `train.warm_start`, a run starts from the champion's adapter and trains
on the rows the champion has not seen plus a seeded replay sample of rows it
has. With `train.max_hours`, steps are capped at what fits in that time at
the step time measured on the last run.
"""

import json
import os
import random
import shutil
import sqlite3

from flywheel import preflight
from flywheel.backends import Backend, get_backend
from flywheel.datasets import canonical, load_version, sha256_text, write_jsonl
from flywheel.evalset import held_out_keys
from flywheel.refs import adapter_for
from flywheel.registry import BASE
from flywheel.stages import Context, recorded

LORA_SHAPE = ("rank", "alpha", "target_modules")


class EvalLeak(RuntimeError):
    pass


def run_id(ctx: Context, dataset: str, parent: str | None) -> str:
    cfg = ctx.config
    settings = {
        "dataset": dataset,
        "base_model": cfg.base_model,
        "chat_template_kwargs": cfg.chat_template_kwargs,
        "train": cfg.train.model_dump(
            mode="json",
            exclude={"python", "env", "preflight", "warm_start", "max_hours", "attention_chunk"},
        ),
    }
    # attention_chunk changes how attention is computed, not what is trained.
    # Added only when set, so ids from before these settings existed still match.
    if cfg.train.warm_start is not None:
        # min_new_rows decides whether to train, not what is trained.
        settings["warm_start"] = cfg.train.warm_start.model_dump(
            mode="json", exclude={"min_new_rows"}
        )
        settings["parent"] = parent
    if cfg.train.max_hours is not None:
        settings["max_hours"] = cfg.train.max_hours
    return f"{cfg.name}-{sha256_text(canonical(settings))[:10]}"


def split(ctx: Context, rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """A seeded split; small datasets keep at least one validation row."""
    hp = ctx.config.train.hyperparameters
    rows = sorted(rows, key=ctx.task.key)
    random.Random(hp.seed).shuffle(rows)
    n_valid = max(1, round(len(rows) * hp.valid_fraction)) if len(rows) > 1 else 0
    return rows[n_valid:], rows[:n_valid]


def labeled_keys(ctx: Context, dataset: str) -> set[str]:
    path = ctx.registry.get_dataset(ctx.config.name, "labeled", dataset)["path"]
    return {ctx.task.key(r) for r in load_version(path)}


def last_attempt(ctx: Context, parent: str) -> sqlite3.Row | None:
    """The newest succeeded run from `parent` with the current recipe."""
    for run in ctx.registry.query(
        "SELECT id, dataset FROM runs WHERE model=? AND status='succeeded' ORDER BY finished DESC",
        (ctx.config.name,),
    ):
        # The id hashes the recipe and the parent, so it matches only if both do.
        if run_id(ctx, run["dataset"], parent) == run["id"]:
            return run
    return None


def rejections_in_a_row(ctx: Context, parent: str | None) -> int:
    """How many of the newest candidates the current champion has turned down,
    counting only runs with the current recipe."""
    reg, name = ctx.registry, ctx.config.name
    champion = reg.champion(name)
    count = 0
    for d in reversed(reg.decisions(name)):
        run = reg.get_run(d["run"])
        if d["champion"] != champion or run is None:
            continue
        if run_id(ctx, run["dataset"], parent) != run["id"]:
            continue
        if d["action"] != "rejected":
            break
        count += 1
    return count


def warm_start_rows(ctx: Context, rows: list[dict]) -> tuple[list[dict], str | None, dict]:
    """The rows to train on, the run to start from (None: a fresh adapter), and counts."""
    cfg, reg, task = ctx.config, ctx.registry, ctx.task
    champion = reg.champion(cfg.name)
    if cfg.train.warm_start is None or champion == BASE:
        return rows, None, {}
    parent = reg.get_run(champion)
    parent_hp = json.loads(parent["params"])["train"]["hyperparameters"]
    hp = cfg.train.hyperparameters.model_dump(mode="json")
    changed = [k for k in LORA_SHAPE if parent_hp[k] != hp[k]]
    if changed:
        raise ValueError(
            f"warm start from {champion} needs the same LoRA shape; {', '.join(changed)} "
            f"changed. Unset train.warm_start for a full retrain."
        )
    seen = labeled_keys(ctx, parent["dataset"])
    new = [r for r in rows if task.key(r) not in seen]
    old = sorted((r for r in rows if task.key(r) in seen), key=task.key)
    n_replay = min(len(old), round(cfg.train.warm_start.replay * len(new)))
    replay = random.Random(cfg.train.hyperparameters.seed).sample(old, n_replay)
    return new + replay, champion, {"new_rows": len(new), "replay_rows": len(replay)}


def seconds_per_step(ctx: Context, backend: Backend) -> float | None:
    for run in ctx.registry.query(
        "SELECT metrics FROM runs WHERE model=? AND backend=? AND status='succeeded' "
        "ORDER BY finished DESC",
        (ctx.config.name, backend.name),
    ):
        metrics = json.loads(run["metrics"] or "{}")
        timed = metrics.get("steps_timed", metrics.get("steps"))
        if metrics.get("seconds") and timed:
            return metrics["seconds"] / timed
    return None


def planned_steps(ctx: Context, backend: Backend, n_rows: int) -> int:
    steps = backend.steps(n_rows)
    max_hours = ctx.config.train.max_hours
    if max_hours is None:
        return steps
    per_step = seconds_per_step(ctx, backend)
    if per_step is None:
        ctx.log(f"train: no measured step time on {backend.name} yet; max_hours not applied")
        return steps
    cap = max(1, int(max_hours * 3600 / per_step))
    if cap < steps:
        ctx.log(
            f"train: {steps} steps capped at {cap} to fit {max_hours} h at {per_step:.0f} s/step"
        )
    return min(steps, cap)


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

    labeled_rows = rows
    rows, parent, counts = warm_start_rows(ctx, rows)
    if parent is not None and counts["new_rows"] < cfg.train.warm_start.min_new_rows:
        ctx.log(
            f"train: {counts['new_rows']} rows that champion {parent} has not seen, "
            f"waiting for {cfg.train.warm_start.min_new_rows}; nothing to train"
        )
        return {"run": None, "skipped": True}
    rid = run_id(ctx, labeled["hash"], parent)
    existing = reg.get_run(rid)
    if existing is not None and existing["status"] == "succeeded":
        ctx.log(f"train: {rid} already trained")
        return {"run": rid, "skipped": True}
    if existing is None:
        rejected = rejections_in_a_row(ctx, parent)
        if rejected >= cfg.gate.max_rejections:
            ctx.log(
                f"train: paused: the gate rejected the last {rejected} candidates with this "
                f"recipe. Change the recipe, or raise gate.max_rejections to keep trying"
            )
            return {"run": None, "skipped": True, "paused_after": rejected}
    # A run already started on this dataset is resumed, not made to wait again.
    if parent is not None and existing is None:
        attempt = last_attempt(ctx, parent)
        if attempt is not None:
            tried = labeled_keys(ctx, attempt["dataset"])
            fresh = sum(task.key(r) not in tried for r in labeled_rows)
            if fresh < cfg.train.warm_start.min_new_rows:
                ctx.log(
                    f"train: {fresh} rows have arrived since {attempt['id']}, the last run from "
                    f"champion {parent}, waiting for {cfg.train.warm_start.min_new_rows}; "
                    f"nothing to train"
                )
                return {"run": None, "skipped": True}

    backend = get_backend(cfg)
    if cfg.train.preflight:
        blocking, warnings = preflight.problems(cfg.root / "runs", backend)
        for w in warnings:
            ctx.log(f"train: warning: {w}")
        if blocking:
            raise RuntimeError("train preflight: " + "; ".join(blocking))

    run_dir = cfg.artifacts_dir / "runs" / rid
    train_rows, valid_rows = split(ctx, rows)
    # A resumed run keeps the step count it started with: the cosine schedule
    # and the checkpoint both depend on it.
    if existing is not None and "steps" in json.loads(existing["params"]):
        steps = json.loads(existing["params"])["steps"]
    else:
        steps = planned_steps(ctx, backend, len(train_rows))
    write_jsonl(run_dir / "data" / "train.jsonl", (task.training_example(r) for r in train_rows))
    write_jsonl(run_dir / "data" / "valid.jsonl", (task.training_example(r) for r in valid_rows))
    params = {
        "dataset": labeled["hash"],
        "base_model": cfg.base_model,
        "backend": backend.name,
        "train": cfg.train.model_dump(mode="json", exclude={"env"}),
        "train_rows": len(train_rows),
        "valid_rows": len(valid_rows),
        "steps": steps,
        "parent": parent,
        **counts,
    }
    reg.upsert_run(rid, cfg.name, labeled["hash"], backend.name, "running", run_dir, params)
    start = f" from {parent}" if parent else ""
    ctx.log(f"train: {rid} on {backend.name}{start}, {len(train_rows)} rows, {steps} steps")
    lock = cfg.runs_dir / "train.pid"
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text(f"{os.getpid()}\n")
    try:
        init = adapter_for(ctx, parent) if parent else None
        metrics = backend.train(run_dir, steps, init, ctx.log)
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
