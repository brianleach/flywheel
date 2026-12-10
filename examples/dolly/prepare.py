"""Prepare the public flywheel example from databricks-dolly-15k (CC BY-SA 3.0).

Takes the closed_qa rows (a passage, a question, a short answer) and writes,
under data-in/example/:

- train.jsonl: 600 labeled rows, the starting training set
- eval.jsonl: 100 labeled rows, the fixed held-out eval
- questions.jsonl: the rest, unlabeled, for `flywheel replay` to send as
  traffic; the teacher labels whatever the served model was asked

Run from the repo root: uv run python examples/dolly/prepare.py
"""

import json
import random
import sys
import urllib.request
from pathlib import Path

URL = (
    "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/"
    "databricks-dolly-15k.jsonl"
)
SYSTEM = "Answer the question from the passage, in one or two sentences."
TRAIN, EVAL = 600, 100


def to_row(record: dict, labeled: bool) -> dict:
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"{record['context']}\n\nQuestion: {record['instruction']}"},
    ]
    if labeled:
        messages.append({"role": "assistant", "content": record["response"]})
    return {"messages": messages}


def split(records: list[dict]) -> dict[str, list[dict]]:
    rows = [r for r in records if r["category"] == "closed_qa" and r["context"].strip()]
    random.Random(0).shuffle(rows)
    return {
        "train": [to_row(r, True) for r in rows[:TRAIN]],
        "eval": [to_row(r, True) for r in rows[TRAIN : TRAIN + EVAL]],
        "questions": [to_row(r, False) for r in rows[TRAIN + EVAL :]],
    }


def main(out: Path) -> None:
    raw = out / "databricks-dolly-15k.jsonl"
    if not raw.exists():
        out.mkdir(parents=True, exist_ok=True)
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, raw)
    records = [json.loads(line) for line in raw.read_text().splitlines() if line.strip()]
    for name, rows in split(records).items():
        path = out / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"{path}: {len(rows)} rows")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data-in/example"))
