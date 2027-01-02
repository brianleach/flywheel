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
import subprocess
from pathlib import Path

from flywheel import preflight, stats
from flywheel.backends import get_backend
from flywheel.datasets import canonical, read_jsonl, sha256_text
from flywheel.evalset import EvalSet, load_eval, load_traffic_eval
from flywheel.openai_client import THINK, ChatClient
from flywheel.refs import adapter_for
from flywheel.registry import BASE
from flywheel.server import ModelServer
from flywheel.stages import Context, recorded
from flywheel.stages.label import unload_ollama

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


PAIRWISE_PROMPT = """You compare two answers to the same question.

Question:
{question}

Answer 1:
{first}

Answer 2:
{second}

Which answer is more correct and more useful to the person who asked? Reply
with 1 or 2, or 0 if they are equally good, and nothing else."""


class JudgeError(RuntimeError):
    """A judge reply with no verdict in it. Scoring it as a tie or a zero would
    let a misconfigured judge pass or fail every candidate without a word."""

    def __init__(self, reply: str):
        super().__init__(
            f"the judge's reply has no verdict: {reply!r}. A thinking model spends its "
            f"few tokens thinking; set reasoning_effort: none on the judge"
        )


class CommandError(RuntimeError):
    """A scoring command that failed or printed no score. Scoring it as a zero
    would let a misconfigured scorer fail every candidate without a word."""

    def __init__(self, key: str, status: str, stderr: str):
        tail = "\n".join(stderr.splitlines()[-20:])
        super().__init__(f"eval command failed on row {key}: {status}. stderr tail:\n{tail}")


def answers_path(ctx: Context, ref: str, evals: EvalSet) -> Path:
    return ctx.config.runs_dir / "gate" / f"{ref}-{evals.hash}.jsonl"


def server_for(ctx: Context, ref: str, folder: str = "gate") -> ModelServer:
    """A server for `ref`, not started yet; its log goes under runs/<model>/<folder>."""
    cfg = ctx.config
    if servers := preflight.running_servers(cfg.root / "runs"):
        raise RuntimeError(f"stop the running model server first ({servers[0]})")
    backend = get_backend(cfg)
    if users := preflight.gpu_users(backend):
        raise RuntimeError(f"the GPU is in use by {', '.join(users)}; wait for it or stop it first")
    return ModelServer(
        backend,
        adapter_for(ctx, ref),
        "127.0.0.1",
        cfg.serve.backend_port or cfg.serve.port + 1,
        ref,
        cfg.runs_dir / folder / f"server-{ref}.log",
        cfg.serve.startup_timeout_s,
    )


def generate(ctx: Context, ref: str, evals: EvalSet) -> list[str]:
    """Answers from `ref` for every eval row, resuming from earlier answers."""
    path = answers_path(ctx, ref, evals)
    done = {r["key"]: r["answer"] for r in read_jsonl(path)} if path.exists() else {}
    keys = [ctx.task.key(r) for r in evals.rows]
    if any(k not in done for k in keys):
        cfg = ctx.config
        server = server_for(ctx, ref)
        path.parent.mkdir(parents=True, exist_ok=True)
        with server, open(path, "a") as out:
            client = ChatClient(
                server.url + "/v1",
                ref,
                "local-only",
                "model under test",
                timeout_s=cfg.eval.timeout_s,
            )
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
        reasoning_effort=judge.reasoning_effort,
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
    if not found:
        raise JudgeError(reply)
    return (int(found.group(1)) - 1) / 9


def command_scores(ctx: Context, ref: str, evals: EvalSet, answers: list[str]) -> list[float]:
    """Scores from running eval.command once per row, for answers only a tool
    can check (a unit test that must run, say). Runs come after generate has
    stopped the model server, so the scorer has the machine to itself, and
    are cached per row under the command's hash, so a stopped gate resumes
    and a changed command rescores."""
    # The command runs locally and flywheel makes no network call for it, so
    # no data_policy check applies.
    command = ctx.config.eval.command
    ident = sha256_text(canonical(command))[:8]
    path = ctx.config.runs_dir / "gate" / f"{ref}-{evals.hash}-command-{ident}.jsonl"
    done = {r["key"]: r["score"] for r in read_jsonl(path)} if path.exists() else {}
    scores = []
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as out:
        for row, answer in zip(evals.rows, answers, strict=True):
            key = ctx.task.key(row)
            if key not in done:
                done[key] = command_one(ctx, key, row, answer)
                out.write(json.dumps({"key": key, "score": done[key]}) + "\n")
                out.flush()
            scores.append(done[key])
    return scores


def command_one(ctx: Context, key: str, row: dict, answer: str) -> float:
    try:
        proc = subprocess.run(
            ctx.config.eval.command,
            input=json.dumps({"key": key, "row": row, "answer": answer}),
            capture_output=True,
            text=True,
            cwd=ctx.config.root,
            timeout=ctx.config.eval.command_timeout_s,
        )
    except subprocess.TimeoutExpired as e:
        stderr = e.stderr.decode(errors="replace") if isinstance(e.stderr, bytes) else e.stderr
        raise CommandError(key, f"timed out after {e.timeout}s", stderr or "") from None
    if proc.returncode != 0:
        raise CommandError(key, f"exit status {proc.returncode}", proc.stderr)
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    try:
        score = float(lines[-1])
    except (IndexError, ValueError):
        score = None
    if score is None or not 0 <= score <= 1:
        last = lines[-1] if lines else ""
        raise CommandError(
            key, f"exit status 0, last stdout line {last!r} is not a score in [0, 1]", proc.stderr
        )
    return score


def row_scores(ctx: Context, ref: str, evals: EvalSet) -> tuple[list[str], list[float]]:
    cfg = ctx.config
    answers = generate(ctx, ref, evals)
    if cfg.eval.metric == "judge":
        scores = judge_scores(ctx, ref, evals, answers)
    elif cfg.eval.metric == "command":
        scores = command_scores(ctx, ref, evals, answers)
    else:
        scores = [
            ctx.task.score(a, ctx.task.label(r), cfg.eval.metric)
            for r, a in zip(evals.rows, answers, strict=True)
        ]
    ctx.registry.put_score(
        cfg.name, ref, evals.hash, cfg.eval.metric, sum(scores) / len(scores), len(scores)
    )
    return answers, scores


def write_report(
    ctx: Context, path: Path, header: str, entries: list[tuple], run: str, champion: str
) -> Path:
    """entries: (change, heading, row, champion answer, candidate answer), written
    from the largest loss to the largest gain."""
    task = ctx.task
    parts = [header, "\nRows are ordered from the largest loss to the largest gain.\n"]
    for i, (_, heading, row, c_ans, k_ans) in enumerate(sorted(entries, key=lambda e: e[0]), 1):
        parts.append(
            f"\n## {i}. {task.key(row)}: {heading}\n\n"
            f"**Question**\n\n{task.input_text(row)}\n\n"
            f"**Reference**\n\n{task.label(row) or '(none)'}\n\n"
            f"**Champion ({champion})**\n\n{c_ans}\n\n"
            f"**Candidate ({run})**\n\n{k_ans}\n"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(parts))
    return path


def compare_refs(
    ctx: Context, run: str, champion: str, evals: EvalSet
) -> tuple[stats.Comparison, Path]:
    """The paired comparison of `run` against `champion`, and its side-by-side report."""
    champ_answers, champ_scores = row_scores(ctx, champion, evals)
    cand_answers, cand_scores = row_scores(ctx, run, evals)
    result = stats.compare(cand_scores, champ_scores, ctx.config.gate.margin)
    header = (
        f"# {run} vs {champion}\n\n"
        f"{ctx.config.eval.metric} on {len(evals.rows)} eval rows (eval set {evals.hash}).\n\n"
        f"- champion {champion}: {result.champion:.4f}\n"
        f"- candidate {run}: {result.candidate:.4f}\n"
        f"- {result.summary()}\n"
        f"- margin {ctx.config.gate.margin}: the gate passes when the interval's low end "
        f"is at or above it\n"
    )
    entries = [
        (k - c, f"{k - c:+.3f} ({c:.3f} to {k:.3f})", row, c_ans, k_ans)
        for row, c_ans, c, k_ans, k in zip(
            evals.rows, champ_answers, champ_scores, cand_answers, cand_scores, strict=True
        )
    ]
    path = ctx.config.runs_dir / "gate" / f"{run}-vs-{champion}-{evals.hash}.md"
    return result, write_report(ctx, path, header, entries, run, champion)


def judge_pair(client: ChatClient, question: str, first: str, second: str) -> int:
    """1 or 2 for the better answer, 0 for a tie."""
    prompt = PAIRWISE_PROMPT.format(question=question, first=first, second=second)
    reply = THINK.sub("", client.complete([{"role": "user", "content": prompt}], 16))
    found = re.search(r"\b([012])\b", reply)
    if not found:
        raise JudgeError(reply)
    return int(found.group(1))


def pairwise_scores(
    ctx: Context, run: str, champion: str, evals: EvalSet, champ: list[str], cand: list[str]
) -> list[float]:
    """Per row, the share of the two orderings in which the judge preferred the
    candidate (a tie counts half). Asking both orders cancels a judge's lean
    toward the first or the second answer."""
    judge = ctx.config.traffic_eval.judge
    ident = sha256_text(canonical(judge.model_dump(include={"base_url", "model"})))[:8]
    path = ctx.config.runs_dir / "gate" / f"pairwise-{run}-vs-{champion}-{evals.hash}-{ident}.jsonl"
    done = {r["key"]: r["score"] for r in read_jsonl(path)} if path.exists() else {}
    client = ChatClient(
        judge.base_url,
        judge.model,
        ctx.config.data_policy,
        "traffic judge",
        judge.api_key_env,
        judge.timeout_s,
        reasoning_effort=judge.reasoning_effort,
    )
    scores = []
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as out:
        for row, c_ans, k_ans in zip(evals.rows, champ, cand, strict=True):
            key = ctx.task.key(row)
            if key not in done:
                question = ctx.task.input_text(row)
                champion_first = judge_pair(client, question, c_ans, k_ans)
                candidate_first = judge_pair(client, question, k_ans, c_ans)
                wins = {0: 0.5, 1: 0.0, 2: 1.0}[champion_first] + {0: 0.5, 1: 1.0, 2: 0.0}[
                    candidate_first
                ]
                done[key] = wins / 2
                out.write(json.dumps({"key": key, "score": done[key]}) + "\n")
                out.flush()
            scores.append(done[key])
    if judge.unload_ollama:
        unload_ollama(client, judge.model)
    return scores


def compare_traffic(
    ctx: Context, run: str, champion: str, evals: EvalSet
) -> tuple[stats.Comparison, Path]:
    """Head to head on held-out traffic. Both models answer every row before
    the judge is asked anything, so no model server runs beside the judge."""
    champ = generate(ctx, champion, evals)
    cand = generate(ctx, run, evals)
    prefs = pairwise_scores(ctx, run, champion, evals, champ, cand)
    result = stats.compare(prefs, [1 - p for p in prefs], 0.0)
    header = (
        f"# {run} vs {champion} on held-out traffic\n\n"
        f"{ctx.config.traffic_eval.judge.model} judged {len(prefs)} traffic rows head to head, "
        f"in both orders (eval set {evals.hash}).\n\n"
        f"- candidate preferred: {result.candidate:.1%} (ties count half)\n"
        f"- {result.summary()}\n"
        f"- the gate rejects a candidate whose interval is entirely below zero\n"
    )
    entries = [
        (p, f"candidate preferred {p:.0%}", row, c_ans, k_ans)
        for p, row, c_ans, k_ans in zip(prefs, evals.rows, champ, cand, strict=True)
    ]
    path = ctx.config.runs_dir / "gate" / f"{run}-vs-{champion}-traffic-{evals.hash}.md"
    return result, write_report(ctx, path, header, entries, run, champion)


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
    note = f"{cfg.eval.metric} on {len(evals.rows)} eval rows ({evals.hash}); {result.summary()}"
    traffic = None
    if cfg.traffic_eval is not None:
        held = load_traffic_eval(cfg, ctx.task, reg)
        if len(held.rows) < cfg.traffic_eval.min_rows:
            ctx.log(
                f"gate: traffic eval skipped: {len(held.rows)} rows, "
                f"needs {cfg.traffic_eval.min_rows}"
            )
        else:
            traffic, traffic_report = compare_traffic(ctx, run, champion, held)
            note += f". Traffic head to head on {len(held.rows)} rows: {traffic.summary()}"
            ctx.log(f"gate: traffic {traffic.summary()}. Report: {traffic_report}")
    traffic_loss = traffic is not None and traffic.high < 0
    passed = result.low >= cfg.gate.margin and not traffic_loss
    action = "pending_approval" if passed else "rejected"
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
        {
            "metric": cfg.eval.metric,
            "rows": len(evals.rows),
            "delta": result.delta,
            "interval": [result.low, result.high],
            "traffic": None
            if traffic is None
            else {
                "rows": len(held.rows),
                "preferred": traffic.candidate,
                "interval": [traffic.low, traffic.high],
            },
        },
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
        "traffic": None
        if traffic is None
        else {"preferred": traffic.candidate, "interval": [traffic.low, traffic.high]},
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


def rollback(ctx: Context, note: str = "") -> str:
    """Make the champion before the current one current again, recorded like an approval."""
    cfg, reg = ctx.config, ctx.registry
    current = reg.champion(cfg.name)
    earlier = [r for r in reversed([BASE, *reg.champions(cfg.name)]) if r != current]
    if current == BASE or not earlier:
        raise PermissionError(f"{cfg.name} has no earlier champion to roll back to")
    previous = earlier[0]
    reg.set_champion(cfg.name, previous)
    reg.record_decision(cfg.name, previous, current, None, None, None, True, "rolled_back", note)
    ctx.log(f"rollback: {previous} is the champion of {cfg.name} again (was {current})")
    return previous
