"""gate: score the newest run against the champion on the fixed eval set.

Answers (and judge scores) are cached per row, so a stopped gate resumes and
the champion is not re-answered for every candidate. The gate passes when the
low end of the paired bootstrap interval on the per-row difference clears
the margin, so a lucky draw on a small eval set does not pass. Every gate
writes a side-by-side report for the approver. A pass only marks the run
`pending_approval`; `flywheel promote <run> --approve` makes it champion.
"""

import json
import re
from pathlib import Path

from flywheel import preflight, stats
from flywheel.backends import get_backend
from flywheel.datasets import canonical, read_jsonl, sha256_text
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


def judge_scores(ctx: Context, ref: str, evals: EvalSet, answers: list[str]) -> list[float]:
    judge = ctx.config.eval.judge
    ident = sha256_text(canonical(judge.model_dump(exclude={"timeout_s", "api_key_env"})))[:8]
    path = ctx.config.runs_dir / "gate" / f"{ref}-{evals.hash}-judge-{ident}.jsonl"
    done = {r["key"]: r["score"] for r in read_jsonl(path)} if path.exists() else {}
    client = ChatClient(
        judge.base_url,
        judge.model,
        ctx.config.data_policy,
        "judge",
        judge.api_key_env,
        judge.timeout_s,
    )
    scores = []
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as out:
        for row, answer in zip(evals.rows, answers, strict=True):
            key = ctx.task.key(row)
            if key not in done:
                done[key] = judge_one(client, ctx, row, answer)
                out.write(json.dumps({"key": key, "score": done[key]}) + "\n")
                out.flush()
            scores.append(done[key])
    return scores


def judge_one(client: ChatClient, ctx: Context, row: dict, answer: str) -> float:
    prompt = JUDGE_PROMPT.format(
        question=ctx.task.input_text(row),
        reference=ctx.task.label(row) or "(none)",
        answer=answer,
    )
    reply = THINK.sub("", client.complete([{"role": "user", "content": prompt}], 16))
    found = re.search(r"\b(10|[1-9])\b", reply)
    return (int(found.group(1)) - 1) / 9 if found else 0.0


def row_scores(ctx: Context, ref: str, evals: EvalSet) -> tuple[list[str], list[float]]:
    cfg = ctx.config
    answers = generate(ctx, ref, evals)
    if cfg.eval.metric == "judge":
        scores = judge_scores(ctx, ref, evals, answers)
    else:
        scores = [
            ctx.task.score(a, ctx.task.label(r), cfg.eval.metric)
            for r, a in zip(evals.rows, answers, strict=True)
        ]
    ctx.registry.put_score(
        cfg.name, ref, evals.hash, cfg.eval.metric, sum(scores) / len(scores), len(scores)
    )
    return answers, scores


def compare_refs(
    ctx: Context, run: str, champion: str, evals: EvalSet
) -> tuple[stats.Comparison, Path]:
    """The paired comparison of `run` against `champion`, and its side-by-side report."""
    champ_answers, champ_scores = row_scores(ctx, champion, evals)
    cand_answers, cand_scores = row_scores(ctx, run, evals)
    result = stats.compare(cand_scores, champ_scores, ctx.config.gate.margin)
    rows = sorted(
        zip(evals.rows, champ_answers, champ_scores, cand_answers, cand_scores, strict=True),
        key=lambda r: r[4] - r[2],
    )
    task, metric = ctx.task, ctx.config.eval.metric
    parts = [
        f"# {run} vs {champion}\n\n"
        f"{metric} on {len(rows)} eval rows (eval set {evals.hash}).\n\n"
        f"- champion {champion}: {result.champion:.4f}\n"
        f"- candidate {run}: {result.candidate:.4f}\n"
        f"- {result.summary()}\n"
        f"- margin {ctx.config.gate.margin}: the gate passes when the interval's low end "
        f"is at or above it\n\n"
        f"Rows are ordered from the largest loss to the largest gain.\n"
    ]
    for i, (row, c_ans, c_score, k_ans, k_score) in enumerate(rows, 1):
        parts.append(
            f"\n## {i}. {task.key(row)}: {k_score - c_score:+.3f} "
            f"({c_score:.3f} to {k_score:.3f})\n\n"
            f"**Question**\n\n{task.input_text(row)}\n\n"
            f"**Reference**\n\n{task.label(row) or '(none)'}\n\n"
            f"**Champion ({champion})**\n\n{c_ans}\n\n"
            f"**Candidate ({run})**\n\n{k_ans}\n"
        )
    path = ctx.config.runs_dir / "gate" / f"{run}-vs-{champion}-{evals.hash}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(parts))
    return result, path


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
    result, report = compare_refs(ctx, run, champion, evals)
    passed = result.low >= cfg.gate.margin
    action = "pending_approval" if passed else "rejected"
    note = f"{cfg.eval.metric} on {len(evals.rows)} eval rows ({evals.hash}); {result.summary()}"
    reg.record_decision(
        cfg.name,
        run,
        champion,
        result.candidate,
        result.champion,
        cfg.gate.margin,
        passed,
        action,
        note,
    )
    ctx.log(
        f"gate: {run} {result.candidate:.4f} vs champion {champion} {result.champion:.4f}; "
        f"{result.summary()} (margin {cfg.gate.margin}): {action}. Report: {report}"
        + (f". Approve with: flywheel promote {run} --approve" if passed else "")
    )
    return {
        "run": run,
        "champion": champion,
        "candidate": result.candidate,
        "champion_score": result.champion,
        "delta": result.delta,
        "interval": [result.low, result.high],
        "wins": result.wins,
        "ties": result.ties,
        "losses": result.losses,
        "report": str(report),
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
