"""label: turn the latest collected dataset into a labeled one.

1. Rules: drop rows whose input matches `drop_if`, drop labeled rows whose
   answer is shorter than `min_answer_chars`, answer unlabeled rows whose
   input matches a fixed response.
2. Teacher: an OpenAI-compatible model answers the rows still unlabeled.
   Answers are cached per row, so a stopped run resumes where it left off,
   and `limit` spreads a large backlog over several nights.
3. Spot check: a seeded random sample written for a human to read.

Rows still unlabeled are left out of the labeled dataset; they wait for the
next run.
"""

import json
import random
import re
from collections import Counter
from pathlib import Path

import httpx

from flywheel.datasets import canonical, load_version, read_jsonl, save_version, sha256_text
from flywheel.openai_client import ChatClient
from flywheel.stages import Context, recorded


def apply_rules(ctx: Context, rows: list[dict]) -> tuple[list[dict], Counter]:
    rules, task = ctx.config.labeler.rules, ctx.task
    drops = [re.compile(p) for p in rules.drop_if]
    responses = [(re.compile(r.match), r.response) for r in rules.responses]
    out, counts = [], Counter()
    for row in rows:
        text = task.input_text(row)
        if any(p.search(text) for p in drops):
            counts["dropped_by_rule"] += 1
            continue
        if task.is_labeled(row):
            if len(task.label(row)) < rules.min_answer_chars:
                counts["dropped_short_answer"] += 1
                continue
        else:
            for pattern, response in responses:
                if pattern.search(text):
                    row = task.with_label(row, response, "rules")
                    counts["labeled_by_rule"] += 1
                    break
        out.append(row)
    return out, counts


def teacher_cache_path(ctx: Context) -> Path:
    teacher = ctx.config.labeler.teacher
    ident = sha256_text(canonical(teacher.model_dump(exclude={"limit", "timeout_s"})))[:12]
    return ctx.config.data_dir / "label-cache" / f"teacher-{ident}.jsonl"


def apply_teacher(
    ctx: Context, rows: list[dict], client: ChatClient | None
) -> tuple[list, Counter]:
    teacher, task = ctx.config.labeler.teacher, ctx.task
    counts = Counter()
    if teacher is None or not any(not task.is_labeled(r) for r in rows):
        return rows, counts
    cache_path = teacher_cache_path(ctx)
    cache = {r["key"]: r["label"] for r in read_jsonl(cache_path)} if cache_path.exists() else {}
    client = client or ChatClient(
        teacher.base_url,
        teacher.model,
        ctx.config.data_policy,
        "teacher labeler",
        teacher.api_key_env,
        teacher.timeout_s,
        reasoning_effort=teacher.reasoning_effort,
    )
    labeler = f"teacher:{teacher.model}"
    out, asked = [], 0
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "a") as cache_file:
        for row in rows:
            if task.is_labeled(row):
                out.append(row)
                continue
            key = task.key(row)
            if key not in cache:
                if teacher.limit is not None and asked >= teacher.limit:
                    counts["waiting"] += 1
                    continue
                asked += 1
                try:
                    answer = client.complete(
                        task.teacher_messages(row), teacher.max_tokens, teacher.temperature
                    )
                except httpx.ConnectError as e:
                    raise RuntimeError(f"teacher at {teacher.base_url} is not reachable") from e
                except (httpx.HTTPError, KeyError, IndexError) as e:
                    ctx.log(f"label: teacher failed on {key}: {e!r}")
                    counts["teacher_failed"] += 1
                    continue
                if not answer:
                    counts["teacher_empty"] += 1
                    continue
                cache[key] = answer
                cache_file.write(json.dumps({"key": key, "label": answer}) + "\n")
                cache_file.flush()
            out.append(task.with_label(row, cache[key], labeler))
            counts["labeled_by_teacher"] += 1
    if teacher.unload_ollama:
        unload_ollama(client, teacher.model)
    return out, counts


def unload_ollama(client: ChatClient, model: str) -> None:
    """ollama's native API unloads a model given keep_alive 0. The client's
    base URL is .../v1; the native API sits beside it."""
    native = str(client.http.base_url).rstrip("/").removesuffix("/v1")
    client.http.post(f"{native}/api/generate", json={"model": model, "keep_alive": 0})


def spot_check(ctx: Context, rows: list[dict], digest: str) -> Path:
    cfg, task = ctx.config.labeler.spot_check, ctx.task
    sample = random.Random(cfg.seed).sample(rows, min(cfg.sample, len(rows)))
    out = ctx.config.runs_dir / "spot-check" / f"{digest}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    parts = [f"# Spot check of labeled dataset {digest}\n\n{len(sample)} of {len(rows)} rows.\n"]
    for i, row in enumerate(sample, 1):
        labeler = row.get("meta", {}).get("labeler", "source")
        parts.append(
            f"\n## {i}. {task.key(row)} ({labeler})\n\n**Input**\n\n{task.input_text(row)}\n\n"
            f"**Label**\n\n{task.label(row)}\n\n- [ ] ok\n"
        )
    out.write_text("".join(parts))
    return out


@recorded("label")
def label(ctx: Context, client: ChatClient | None = None) -> dict:
    cfg, task = ctx.config, ctx.task
    collected = ctx.registry.latest_dataset(cfg.name, "collected")
    if collected is None:
        raise RuntimeError("nothing collected yet; run the collect stage first")
    rows, counts = apply_rules(ctx, load_version(collected["path"]))
    rows, teacher_counts = apply_teacher(ctx, rows, client)
    counts.update(teacher_counts)
    labeled = [r for r in rows if task.is_labeled(r)]
    counts["waiting"] += len(rows) - len(labeled)
    if not labeled:
        raise ValueError("no labeled rows")
    manifest = {"model": cfg.name, "parent": collected["hash"], "counts": dict(counts)}
    digest, path, created = save_version(cfg.data_dir, "labeled", labeled, manifest)
    ctx.registry.add_dataset(cfg.name, "labeled", digest, path, len(labeled), collected["hash"])
    check = spot_check(ctx, labeled, digest)
    ctx.log(
        f"label: {len(labeled)} labeled rows -> {digest}{'' if created else ' (unchanged)'}; "
        f"{dict(counts)}; spot check {check}"
    )
    return {
        "dataset": digest,
        "rows": len(labeled),
        "counts": dict(counts),
        "spot_check": str(check),
    }
