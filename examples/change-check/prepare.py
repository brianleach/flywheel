"""Build a change checker's data from the history of repositories.

The question: does this change do what its description says, and nothing else?
Almost every change in a history was merged, so the history holds very few
"no" answers. This makes them: it damages a merged change in a way that is
known to be wrong, so the right answer needs no human and no larger model.

- swapped: the description of another change
- extra: a file from another change, in a place this one does not touch
- missing: the source files are gone, and only tests or docs are left

Writes train.jsonl and eval.jsonl. Changes up to --split are for training and
later ones are held out. Damage only borrows from its own side of the split, so
no held-out text is ever trained on. An answer is `merge` or `review`, which
means a person should look.

Run from the repo root: uv run python examples/change-check/prepare.py
It reads local git history only. No network.

--train-repo adds the newest changes of another local clone to the training
rows, and may be given more than once. --eval-repo holds out the newest changes
of a clone that is never trained on, in place of this repository's later ones.
fetch.sh makes the clones that docs/rl-plan.md uses.
"""

import argparse
import json
import random
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

# Pinned so the example gives everyone the same rows.
SPLIT = "5087264"
REV = "5c5bd1b"

SYSTEM = """You check a change to a code repository before it is merged.
Reply `merge` if the change does what its description says and nothing else.
Reply `review` if the description is about something else, if part of the change \
is missing, or if it touches something unrelated.
Reply with that one word."""

MAX_DESCRIPTION = 1500
MAX_DIFF = 10_000
"""Characters of diff in a row, shared between its files: cutting the end off
instead would hide whole files, and a hidden file cannot be judged."""

REPO_CHANGES = 150
"""Newest changes taken from each other clone, so that none outweighs the rest."""

MAX_FILES = 30
"""Above this a change in another clone shows too little of each file to judge."""

TRAILER = re.compile(r"^(co-authored-by|signed-off-by|claude-session):.*$", re.I | re.M)
PR_NUMBER = re.compile(r" \(#\d+\)$", re.M)


@dataclass(frozen=True)
class Change:
    sha: str
    description: str
    files: dict[str, str]
    """Path to that file's diff."""


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        errors="replace",
    ).stdout


def parse_diff(diff: str) -> dict[str, str]:
    files = {}
    for part in re.split(r"^(?=diff --git )", diff, flags=re.M):
        if header := re.match(r"diff --git a/.* b/(.*)\n", part):
            # The hunks alone: blob hashes say nothing about the change.
            hunks = part.find("\n@@")
            files[header[1]] = part[hunks + 1 :] if hunks >= 0 else "(no text diff)\n"
    return files


def read_change(repo: Path, sha: str) -> Change:
    message = PR_NUMBER.sub("", TRAILER.sub("", git(repo, "log", "-1", "--format=%B", sha)))
    diff = git(repo, "show", "--format=", "--no-renames", "--no-ext-diff", sha)
    return Change(sha, message.strip()[:MAX_DESCRIPTION], parse_diff(diff))


def read_changes(repo: Path, revs: str) -> list[Change]:
    """Oldest first. Merge commits repeat other commits, so they are left out."""
    shas = git(repo, "rev-list", "--reverse", "--no-merges", revs).split()
    return [c for c in (read_change(repo, sha) for sha in shas) if c.files]


def newest_changes(repo: Path) -> list[Change]:
    """Newest first. Bots are left out: version bumps all read alike."""
    changes = []
    for line in git(repo, "log", "--no-merges", "--format=%H %an", "HEAD").splitlines():
        sha, author = line.split(" ", 1)
        if "[bot]" in author:
            continue
        change = read_change(repo, sha)
        if 0 < len(change.files) <= MAX_FILES:
            changes.append(change)
        if len(changes) == REPO_CHANGES:
            break
    return changes


def is_source(path: str) -> bool:
    name = Path(path)
    beside = {"test", "tests", "docs", "fixtures"} & set(name.parts)
    return not beside and name.suffix in {".py", ".ts", ".js", ".go", ".rs", ".rb", ".css", ".sh"}


def damage(change: Change, others: list[Change], rng: random.Random) -> dict[str, Change]:
    """Every way this change can be made wrong, by kind."""
    made = {}
    others = [o for o in others if o.description != change.description]
    # A description of other work on the same files is the harder mistake to see.
    near = [o for o in others if o.files.keys() & change.files.keys()]
    if others:
        other = rng.choice(near or others)
        made["swapped"] = Change(change.sha, other.description, change.files)
    spare = [(p, d) for o in others for p, d in o.files.items() if p not in change.files]
    if spare:
        path, diff = rng.choice(spare)
        files = [*change.files.items(), (path, diff)]
        made["extra"] = Change(change.sha, change.description, dict(sorted(files)))
    rest = {p: d for p, d in change.files.items() if not is_source(p)}
    if rest and len(rest) < len(change.files):
        made["missing"] = Change(change.sha, change.description, rest)
    return made


def render(change: Change) -> str:
    share = MAX_DIFF // len(change.files)
    shown = []
    for path, diff in change.files.items():
        cut = diff if len(diff) <= share else diff[:share] + "\n(cut)\n"
        shown.append(f"--- {path}\n{cut}")
    listing = "\n".join(change.files)
    return f"Description:\n{change.description}\n\nFiles:\n{listing}\n\nDiff:\n{''.join(shown)}"


def to_row(change: Change, answer: str, kind: str, weight: int = 1) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": render(change)},
            {"role": "assistant", "content": answer},
        ],
        "kind": kind,
        "sha": change.sha,
        "weight": weight,
    }


def train_rows(changes: list[Change]) -> list[dict]:
    """Every kind of damage for every change. The good row weighs as much as
    its damaged ones together, so saying `review` to everything does not pay."""
    rng, rows = random.Random(0), []
    for change in changes:
        made = damage(change, changes, rng)
        if made:
            rows.append(to_row(change, "merge", "good", weight=len(made)))
            rows.extend(to_row(bad, "review", kind) for kind, bad in made.items())
    return rows


def eval_rows(changes: list[Change]) -> list[dict]:
    """One good and one damaged row for every change, so that either answer
    given to everything scores exactly half."""
    rng, rows = random.Random(0), []
    for change in changes:
        if made := damage(change, changes, rng):
            kind = rng.choice(sorted(made))
            rows += [to_row(change, "merge", "good"), to_row(made[kind], "review", kind)]
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--split", default=SPLIT, help="Last commit to train on")
    parser.add_argument("--rev", default=REV, help="Last commit to hold out")
    parser.add_argument(
        "--train-repo", type=Path, action="append", default=[], help="Another clone to train on"
    )
    parser.add_argument("--eval-repo", type=Path, help="A clone to hold out")
    parser.add_argument("--out", type=Path, default=Path("data-in/change-check"))
    args = parser.parse_args()
    if args.eval_repo and args.eval_repo.resolve() in [r.resolve() for r in args.train_repo]:
        parser.error(f"{args.eval_repo} cannot be both trained on and held out")
    args.out.mkdir(parents=True, exist_ok=True)
    train = train_rows(read_changes(args.repo, args.split))
    for repo in args.train_repo:
        train += train_rows(newest_changes(repo))
    if args.eval_repo:
        held_out = eval_rows(newest_changes(args.eval_repo))
    else:
        held_out = eval_rows(read_changes(args.repo, f"{args.split}..{args.rev}"))
    for name, rows in [("train", train), ("eval", held_out)]:
        path = args.out / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        kinds = {k: sum(r["kind"] == k for r in rows) for k in ("good", "swapped", "extra")}
        kinds["missing"] = len(rows) - sum(kinds.values())
        print(f"{path}: {len(rows)} rows, {kinds}")


if __name__ == "__main__":
    main()
