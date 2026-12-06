"""gate: score the newest run against the champion on the fixed eval set.

Scores are cached per (ref, eval set, metric), and answers per row, so a
stopped gate resumes and the champion is not re-scored for every candidate.
A pass only marks the run `pending_approval`; `flywheel promote <run>
--approve` makes it champion.
"""

import json
import re
from pathlib import Path

from flywheel import preflight
from flywheel.backends import get_backend
from flywheel.datasets import read_jsonl
from flywheel.evalset import EvalSet, load_eval
from flywheel.openai_client import THINK, ChatClient
from flywheel.refs import adapter_for
from flywheel.server import ModelServer
from flywheel.stages import Context, recorded

JUDGE_PROMPT = """You grade an answer against a reference answer.

Question:
{question}

Reference answer:
{reference}

Answer to grade:
{answer}

How well does the answer to grade match the reference in correctness and
usefulness? Reply with a single integer from 1 (wrong or useless) to 10
(as good as the reference or better), and nothing else."""


def answers_path(ctx: Context, ref: str, evals: EvalSet) -> Path:
    return ctx.config.runs_dir / "gate" / f"{ref}-{evals.hash}.jsonl"


def generate(ctx: Context, ref: str, evals: EvalSet) -> list[str]:
    """Answers from `ref` for every eval row, resuming from earlier answers."""
    path = answers_path(ctx, ref, evals)
    done = {r["key"]: r["answer"] for r in read_jsonl(path)} if path.exists() else {}
    keys = [ctx.task.key(r) for r in evals.rows]
    if any(k not in done for k in keys):
        cfg = ctx.config
        if servers := preflight.running_servers(cfg.root / "runs"):
            raise RuntimeError(f"stop the running model server first ({servers[0]})")
        port = cfg.serve.backend_port or cfg.serve.port + 1
        server = ModelServer(
            get_backend(cfg),
            adapter_for(ctx, ref),
            "127.0.0.1",
            port,
            ref,
            cfg.runs_dir / "gate" / f"server-{ref}.log",
            cfg.serve.startup_timeout_s,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        with server, open(path, "a") as out:
            client = ChatClient(server.url + "/v1", ref, "local-only", "model under test")
            for key, row in zip(keys, evals.rows, strict=True):
                if key in done:
                    continue
                messages = ctx.task.model_request(row)["messages"]
                done[key] = client.complete(messages, cfg.eval.max_tokens)
                out.write(json.dumps({"key": key, "answer": done[key]}) + "\n")
                out.flush()
            ctx.log(f"gate: {ref} answered {len(keys)} eval rows")
    return [done[k] for k in keys]


def judge_scores(ctx: Context, evals: EvalSet, answers: list[str]) -> list[float]:
    judge = ctx.config.eval.judge
    client = ChatClient(
        judge.base_url,
        judge.model,
        ctx.config.data_policy,
        "judge",
        judge.api_key_env,
        judge.timeout_s,
    )
    scores = []
    for row, answer in zip(evals.rows, answers, strict=True):
        prompt = JUDGE_PROMPT.format(
            question=ctx.task.input_text(row),
            reference=ctx.task.label(row) or "(none)",
            answer=answer,
        )
        reply = THINK.sub("", client.complete([{"role": "user", "content": prompt}], 16))
        found = re.search(r"\b(10|[1-9])\b", reply)
        scores.append((int(found.group(1)) - 1) / 9 if found else 0.0)
    return scores


def score_ref(ctx: Context, ref: str, evals: EvalSet) -> float:
    cfg = ctx.config
    metric = cfg.eval.metric
    cached = ctx.registry.get_score(cfg.name, ref, evals.hash, metric)
    if cached is not None:
        return cached
    answers = generate(ctx, ref, evals)
    if metric == "judge":
        scores = judge_scores(ctx, evals, answers)
    else:
        scores = [
            ctx.task.score(a, ctx.task.label(r), metric)
            for r, a in zip(evals.rows, answers, strict=True)
        ]
    score = sum(scores) / len(scores)
    ctx.registry.put_score(cfg.name, ref, evals.hash, metric, score, len(scores))
    return score


@recorded("gate")
def gate(ctx: Context, run: str | None = None) -> dict:
    cfg, reg = ctx.config, ctx.registry
    if run is None:
        latest = reg.latest_run(cfg.name)
        if latest is None:
            raise RuntimeError("no finished training run to gate")
        run = latest["id"]
    champion = reg.champion(cfg.name)
    if run == champion:
        ctx.log(f"gate: {run} is already the champion")
        return {"run": run, "action": "is_champion"}
    for d in reg.decisions(cfg.name, run):
        if d["champion"] == champion and d["action"] in {"pending_approval", "rejected"}:
            ctx.log(f"gate: {run} vs {champion} already decided: {d['action']}")
            return {"run": run, "action": d["action"], "repeat": True}
    evals = load_eval(cfg, ctx.task)
    champ_score = score_ref(ctx, champion, evals)
    cand_score = score_ref(ctx, run, evals)
    passed = cand_score >= champ_score + cfg.gate.margin
    action = "pending_approval" if passed else "rejected"
    note = f"{cfg.eval.metric} on {len(evals.rows)} eval rows ({evals.hash})"
    reg.record_decision(
        cfg.name, run, champion, cand_score, champ_score, cfg.gate.margin, passed, action, note
    )
    ctx.log(
        f"gate: {run} {cand_score:.4f} vs champion {champion} {champ_score:.4f} "
        f"(margin {cfg.gate.margin}): {action}"
        + (f". Approve with: flywheel promote {run} --approve" if passed else "")
    )
    return {
        "run": run,
        "champion": champion,
        "candidate": cand_score,
        "champion_score": champ_score,
        "action": action,
    }


def promote(ctx: Context, run: str, approve: bool, note: str = "") -> str:
    """Make `run` champion. Needs a passing gate against the current champion
    and an explicit approval; every outcome is recorded."""
    cfg, reg = ctx.config, ctx.registry
    champion = reg.champion(cfg.name)
    gated = [
        d
        for d in reg.decisions(cfg.name, run)
        if d["champion"] == champion and d["action"] in {"pending_approval", "rejected"}
    ]
    if not gated or gated[-1]["action"] != "pending_approval":
        state = gated[-1]["action"] if gated else "not gated"
        raise PermissionError(
            f"{run} has no passing gate against the current champion {champion} ({state}); "
            f"run the gate stage first"
        )
    last = gated[-1]
    action = "approved" if approve else "declined"
    if approve:
        reg.set_champion(cfg.name, run)
        ctx.log(f"promote: {run} is now the champion of {cfg.name} (was {champion})")
    reg.record_decision(
        cfg.name,
        run,
        champion,
        last["candidate_score"],
        last["champion_score"],
        last["margin"],
        True,
        action,
        note,
    )
    return action
