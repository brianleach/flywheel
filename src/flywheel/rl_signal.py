"""Whether RL has anything to learn from, before any training.

GRPO compares several answers to one question, so a question whose answers all
score the same teaches nothing. This asks a model each of a sample of training
rows several times, scores the answers with the gate's own metric, and reports
how many rows give a spread. Samples are cached, so a stopped check resumes.
"""

import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from statistics import fmean

from flywheel.datasets import canonical, load_version, read_jsonl, sha256_text
from flywheel.evalset import held_out_keys
from flywheel.openai_client import ChatClient
from flywheel.stages import Context
from flywheel.stages.gate import command_one, server_for
from flywheel.stats import TIE

REASON = (
    "\n\nFirst give your reason in one or two short sentences. Then end with one last "
    "line: `Answer:` followed by the reply asked for above and nothing else."
)
LEAD_IN = re.compile(r".*\b(?:answer|reply)\b(?:\W*:|\s+is\b)\W*|\W*reply\W+", re.IGNORECASE)
REASON_TOKENS = 200
MAX_LABELS = 6
"""Up to this many different right answers, the report counts how often each is given."""


@dataclass(frozen=True)
class Sampling:
    groups: int = 40
    samples: int = 8
    temperature: float = 1.0
    reason: bool = False
    by: str | None = None


@dataclass
class Group:
    kind: str
    label: str
    answers: list[str]
    scores: list[float]

    @property
    def flat(self) -> bool:
        return max(self.scores) - min(self.scores) <= TIE


@dataclass
class SignalCheck:
    ref: str
    sampling: Sampling
    groups: list[Group]

    def kinds(self) -> dict[str, list[Group]]:
        found = defaultdict(list)
        for group in self.groups:
            found[group.kind].append(group)
        return dict(sorted(found.items()))

    def problems(self, max_no_signal: float) -> list[str]:
        found = []
        flat = fmean(g.flat for g in self.groups)
        if flat > max_no_signal:
            found.append(
                f"{flat:.0%} of rows give answers that all score the same "
                f"(the limit is {max_no_signal:.0%}), so RL would learn little"
            )
        for kind, groups in self.kinds().items():
            if all(max(g.scores) <= TIE for g in groups):
                found.append(f"no answer to any {kind} row scored above 0: nothing to reinforce")
        return found

    def render(self) -> str:
        s = self.sampling
        lines = [
            f"{self.ref}: {len(self.groups)} training rows, {s.samples} answers each, "
            f"temperature {s.temperature:g}{', reason first' if s.reason else ''}",
            f"{'rows':<12}{'count':>6}{'mean score':>12}{'no spread':>11}{'never right':>13}",
        ]
        kinds = self.kinds()
        if len(kinds) > 1:
            kinds["all"] = self.groups
        for kind, groups in kinds.items():
            lines.append(
                f"{kind[:11]:<12}{len(groups):>6}"
                f"{fmean(fmean(g.scores) for g in groups):>12.3f}"
                f"{fmean(g.flat for g in groups):>11.0%}"
                f"{fmean(max(g.scores) <= TIE for g in groups):>13.0%}"
            )
        labels = {plain(g.label) for g in self.groups}
        if len(labels) <= MAX_LABELS:
            answers = [plain(a) for g in self.groups for a in g.answers]
            given = Counter(a if a in labels else "anything else" for a in answers)
            total = sum(given.values())
            lines.append(
                "answers given: "
                + ", ".join(f"{a} {n / total:.0%}" for a, n in given.most_common())
            )
        return "\n".join(lines)


def plain(answer: str) -> str:
    """Without case or punctuation, as the exact metric compares answers."""
    return " ".join(re.findall(r"\w+", answer.lower()))


def kind_of(row: dict, by: str | None) -> str:
    return "all" if by is None else str((row.get("meta") or {}).get(by, "(none)"))


def choose_rows(ctx: Context, sampling: Sampling) -> tuple[str, list[dict]]:
    """The labeled dataset's hash and a fixed sample of its rows, taken from
    each kind in turn so that a rare kind is not missed."""
    dataset = ctx.registry.latest_dataset(ctx.config.name, "labeled")
    if dataset is None:
        raise RuntimeError("no labeled dataset; run --stage collect and --stage label first")
    held_out = held_out_keys(ctx.config, ctx.task, ctx.registry)
    rows = sorted(load_version(dataset["path"]), key=ctx.task.key)
    rows = [r for r in rows if ctx.task.is_labeled(r) and ctx.task.key(r) not in held_out]
    random.Random(0).shuffle(rows)
    by_kind = defaultdict(list)
    for row in rows:
        by_kind[kind_of(row, sampling.by)].append(row)
    if sampling.by and by_kind.keys() == {"(none)"}:
        raise ValueError(f"no training row has a field named {sampling.by!r}")
    chosen = []
    while len(chosen) < min(sampling.groups, len(rows)):
        for kind in sorted(by_kind):
            if by_kind[kind] and len(chosen) < sampling.groups:
                chosen.append(by_kind[kind].pop())
    return dataset["hash"], chosen


def question(ctx: Context, row: dict, reason: bool) -> list[dict]:
    messages = ctx.task.model_request(row)["messages"]
    if not reason:
        return messages
    *before, last = messages
    return [*before, {**last, "content": last["content"] + REASON}]


def final_answer(answer: str) -> str:
    """The last line, or what follows "Answer:" on it."""
    lines = [line.strip() for line in answer.splitlines() if line.strip()]
    if not lines:
        return ""
    lead_in = LEAD_IN.match(lines[-1])
    return lines[-1][lead_in.end() :] if lead_in else lines[-1]


def sample(ctx: Context, ref: str, dataset: str, rows: list[dict], s: Sampling) -> list[list[str]]:
    """`s.samples` answers from `ref` to each row, resuming from earlier ones."""
    # Every setting that changes an answer; how many rows or kinds does not.
    settings = asdict(s) | {
        "max_tokens": ctx.config.eval.max_tokens,
        "ask": REASON,
        "base_model": ctx.config.base_model,
        "chat_template_kwargs": ctx.config.chat_template_kwargs,
    }
    del settings["groups"], settings["by"]
    ident = sha256_text(canonical(settings))[:8]
    path = ctx.config.runs_dir / "signal" / f"{ref}-{dataset}-{ident}.jsonl"
    done = {r["key"]: r["answers"] for r in read_jsonl(path)} if path.exists() else {}
    keys = [ctx.task.key(r) for r in rows]
    if missing := [(k, r) for k, r in zip(keys, rows, strict=True) if k not in done]:
        server = server_for(ctx, ref, "signal")
        max_tokens = ctx.config.eval.max_tokens + (REASON_TOKENS if s.reason else 0)
        path.parent.mkdir(parents=True, exist_ok=True)
        with server, open(path, "a") as out:
            client = ChatClient(
                server.url + "/v1",
                ref,
                "local-only",
                "model under test",
                timeout_s=ctx.config.eval.timeout_s,
            )
            for i, (key, row) in enumerate(missing, 1):
                messages = question(ctx, row, s.reason)
                done[key] = [
                    client.complete(messages, max_tokens, s.temperature) for _ in range(s.samples)
                ]
                out.write(json.dumps({"key": key, "answers": done[key]}) + "\n")
                out.flush()
                if i % 10 == 0 or i == len(missing):
                    ctx.log(f"rl-signal: {i} of {len(missing)} rows answered")
    return [done[k] for k in keys]


def check_signal(ctx: Context, ref: str, sampling: Sampling) -> SignalCheck:
    metric = ctx.config.eval.metric
    if metric == "judge":
        raise ValueError("rl-signal scores with a local metric or a command, not with a judge")
    dataset, rows = choose_rows(ctx, sampling)
    if not rows:
        raise RuntimeError("the labeled dataset has no rows to train on")
    groups = []
    for row, answers in zip(rows, sample(ctx, ref, dataset, rows, sampling), strict=True):
        if sampling.reason:
            answers = [final_answer(a) for a in answers]
        label = ctx.task.label(row)
        if metric == "command":
            # Repeats are common at one word an answer; each different one runs once.
            by_answer = {a: command_one(ctx, ctx.task.key(row), row, a) for a in set(answers)}
            scores = [by_answer[a] for a in answers]
        else:
            scores = [ctx.task.score(a, label, metric) for a in answers]
        groups.append(Group(kind_of(row, sampling.by), label, answers, scores))
    return SignalCheck(ref, sampling, groups)
