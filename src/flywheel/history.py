"""One line per training run: what it trained on, what the gate said, and
what a human decided. The record the loop is judged by."""

import json
from datetime import datetime

from flywheel.registry import Registry


def cycles(reg: Registry, model: str) -> list[dict]:
    out = []
    for run in reg.query("SELECT * FROM runs WHERE model=? ORDER BY created", (model,)):
        params = json.loads(run["params"])
        metrics = json.loads(run["metrics"] or "{}")
        decisions = reg.decisions(model, run["id"])
        gated = [d for d in decisions if d["action"] in {"pending_approval", "rejected"}]
        last = gated[-1] if gated else None
        details = json.loads(last["details"]) if last and last["details"] else {}
        out.append(
            {
                "date": datetime.fromtimestamp(run["created"]).strftime("%Y-%m-%d"),
                "run": run["id"],
                "parent": params.get("parent"),
                "rows": params.get("train_rows", 0) + params.get("valid_rows", 0),
                "new_rows": params.get("new_rows"),
                "train_hours": metrics["seconds"] / 3600 if metrics.get("seconds") else None,
                "delta": details.get("delta")
                if details
                else (last["candidate_score"] - last["champion_score"] if last else None),
                "interval": details.get("interval"),
                "traffic": details.get("traffic"),
                "gate": last["action"] if last else run["status"],
                "decision": decisions[-1]["action"] if decisions else None,
            }
        )
    return out


def render(rows: list[dict]) -> str:
    def interval(lo_hi):
        return f"[{lo_hi[0]:+.3f}, {lo_hi[1]:+.3f}]"

    lines = [
        f"{'date':10}  {'run':24}  {'rows':>5}  {'new':>5}  {'train h':>7}  "
        f"{'delta':>7}  {'interval':18}  {'traffic':16}  decision"
    ]
    for r in rows:
        traffic = r["traffic"]
        lines.append(
            f"{r['date']:10}  {r['run']:24}  {r['rows']:>5}  "
            f"{'' if r['new_rows'] is None else r['new_rows']:>5}  "
            f"{'' if r['train_hours'] is None else f'{r["train_hours"]:.1f}':>7}  "
            f"{'' if r['delta'] is None else f'{r["delta"]:+.3f}':>7}  "
            f"{interval(r['interval']) if r['interval'] else '':18}  "
            f"{f'{traffic["preferred"]:.0%} preferred' if traffic else '':16}  "
            f"{r['decision'] or r['gate']}"
        )
    return "\n".join(lines)
