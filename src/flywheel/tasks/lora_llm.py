"""lora-llm: chat fine-tuning of a causal LM. A row is
{"messages": [...], "meta": {...}}; it is labeled when the last message is a
non-empty assistant turn."""

import re
from collections import Counter

from flywheel.datasets import canonical, sha256_text
from flywheel.tasks.base import Task

ROLES = {"system", "user", "assistant"}


class LoraLLM(Task):
    name = "lora-llm"

    def normalize(self, raw: dict) -> dict | None:
        if "messages" in raw:
            messages = raw["messages"]
        elif "prompt" in raw:
            messages = [{"role": "user", "content": raw["prompt"]}]
            if raw.get("completion"):
                messages.append({"role": "assistant", "content": raw["completion"]})
        else:
            return None
        if not isinstance(messages, list) or not messages:
            return None
        clean = []
        for m in messages:
            if not isinstance(m, dict) or m.get("role") not in ROLES:
                return None
            if not isinstance(m.get("content"), str):
                return None
            clean.append({"role": m["role"], "content": m["content"]})
        if not any(m["role"] == "user" for m in clean):
            return None
        meta = {k: v for k, v in raw.items() if k not in {"messages", "prompt", "completion"}}
        return {"messages": clean, "meta": meta}

    def from_traffic(self, record: dict) -> dict | None:
        request = record.get("request") or {}
        row = self.normalize({"messages": request.get("messages")})
        if row is None:
            return None
        response = record.get("response") or {}
        served = ((response.get("choices") or [{}])[0].get("message") or {}).get("content")
        row["meta"] = {"source": "traffic", "served_at": record.get("ts"), "served": served}
        # A shadow copy's closing assistant turn is the site's own answer (the
        # proxy did not send it upstream), so it is the label. Elsewhere a
        # closing assistant turn is a prefill, not an answer.
        if record.get("shadow") and self.is_labeled(row):
            row["meta"]["labeler"] = "site"
        else:
            row["messages"] = self._prompt(row)
        return row

    @staticmethod
    def _prompt(row: dict) -> list[dict]:
        messages = row["messages"]
        while messages and messages[-1]["role"] == "assistant":
            messages = messages[:-1]
        return messages

    def key(self, row: dict) -> str:
        return sha256_text(canonical({"prompt": self._prompt(row)}))[:24]

    def is_labeled(self, row: dict) -> bool:
        last = row["messages"][-1]
        return last["role"] == "assistant" and bool(last["content"].strip())

    def input_text(self, row: dict) -> str:
        users = [m["content"] for m in self._prompt(row) if m["role"] == "user"]
        return users[-1] if users else ""

    def label(self, row: dict) -> str | None:
        return row["messages"][-1]["content"] if self.is_labeled(row) else None

    def with_label(self, row: dict, label: str, labeler: str) -> dict:
        messages = [*self._prompt(row), {"role": "assistant", "content": label}]
        return {"messages": messages, "meta": {**row.get("meta", {}), "labeler": labeler}}

    def teacher_messages(self, row: dict) -> list[dict]:
        return self._prompt(row)

    def model_request(self, row: dict) -> dict:
        return {"messages": self._prompt(row)}

    def training_example(self, row: dict) -> dict:
        example = {"messages": row["messages"]}
        weight = (row.get("meta") or {}).get("weight")
        if weight is not None:
            example["weight"] = weight
        return example

    def score(self, prediction: str, reference: str, metric: str) -> float:
        if metric == "exact":
            return float(_norm(prediction) == _norm(reference))
        if metric == "contains":
            return float(_norm(reference) in _norm(prediction))
        if metric == "token_f1":
            return token_f1(prediction, reference)
        raise ValueError(f"lora-llm cannot score metric {metric!r} locally")


def _norm(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def token_f1(prediction: str, reference: str) -> float:
    p, r = _norm(prediction).split(), _norm(reference).split()
    if not p or not r:
        return float(p == r)
    common = sum((Counter(p) & Counter(r)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(r)
    return 2 * precision * recall / (precision + recall)
