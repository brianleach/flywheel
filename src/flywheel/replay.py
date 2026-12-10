"""Send questions from a JSONL file through the serving proxy, the way users
would, so the requests and answers land in the traffic log for collect.

A question already in the traffic log is skipped, so running it again sends
the next batch.
"""

from pathlib import Path

from flywheel.datasets import read_jsonl
from flywheel.openai_client import ChatClient
from flywheel.sources import traffic_dir
from flywheel.stages import Context


def logged_keys(ctx: Context) -> set[str]:
    keys = set()
    for f in sorted(traffic_dir(ctx.config).glob("*.jsonl")):
        for record in read_jsonl(f):
            row = ctx.task.from_traffic(record)
            if row is not None:
                keys.add(ctx.task.key(row))
    return keys


def replay(ctx: Context, path: Path, count: int, client: ChatClient | None = None) -> int:
    cfg, task = ctx.config, ctx.task
    client = client or ChatClient(
        f"http://{cfg.serve.host}:{cfg.serve.port}/v1",
        cfg.name,
        cfg.data_policy,
        "replay",
        timeout_s=cfg.serve.startup_timeout_s,
    )
    logged = logged_keys(ctx)
    sent = 0
    for raw in read_jsonl(path):
        if sent >= count:
            break
        row = task.normalize(raw)
        if row is None or task.key(row) in logged:
            continue
        client.complete(task.model_request(row)["messages"], cfg.serve.max_tokens)
        sent += 1
        ctx.log(f"replay: {sent}/{count} {task.input_text(row)[:60]!r}")
    return sent
