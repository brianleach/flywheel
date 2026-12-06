"""Month-to-date use of the box, and progress toward paying for it.

Busy hours come from the registry: label, train and gate stage runs count as
train hours, serve sessions as serve hours. Overlaps are merged so an hour
is never counted twice. Idle is whatever is left of the month so far.
"""

import time
from dataclasses import dataclass
from datetime import datetime

from flywheel.config import Scoreboard
from flywheel.registry import Registry

TRAIN_STAGES = ("label", "train", "gate")


def merged_hours(intervals: list[tuple[float, float]], start: float, end: float) -> float:
    clipped = sorted((max(a, start), min(b, end)) for a, b in intervals if b > start and a < end)
    total, current = 0.0, None
    for a, b in clipped:
        if current and a <= current[1]:
            current = (current[0], max(current[1], b))
        else:
            if current:
                total += current[1] - current[0]
            current = (a, b)
    if current:
        total += current[1] - current[0]
    return total / 3600


@dataclass
class Board:
    month: str
    elapsed_hours: float
    train_hours: float
    serve_hours: float
    idle_hours: float
    tokens_served: int
    rental_equivalent: float
    displaced_spend: float
    value_to_date: float
    hardware_cost: float

    @property
    def payback(self) -> float:
        return self.value_to_date / self.hardware_cost if self.hardware_cost else 0.0


def month_start(now: float) -> float:
    d = datetime.fromtimestamp(now)
    return datetime(d.year, d.month, 1).timestamp()


def compute(reg: Registry, rates: Scoreboard, now: float | None = None) -> Board:
    now = now or time.time()
    start = month_start(now)
    placeholders = ",".join("?" * len(TRAIN_STAGES))
    train = [
        (r["started"], r["ended"] or now)
        for r in reg.query(
            f"SELECT started, ended FROM stage_runs WHERE stage IN ({placeholders})", TRAIN_STAGES
        )
    ]
    sessions = reg.query("SELECT * FROM serve_sessions")
    serve = [(s["started"], s["ended"] or now) for s in sessions]

    def window(a, b):
        train_h = merged_hours(train, a, b)
        serve_h = merged_hours(serve, a, b)
        busy_h = merged_hours(train + serve, a, b)
        tokens = sum(
            s["prompt_tokens"] + s["completion_tokens"] for s in sessions if a <= s["started"] < b
        )
        value = busy_h * rates.hourly_rate + tokens / 1e6 * rates.price_per_million_tokens
        return train_h, serve_h, busy_h, tokens, value

    train_h, serve_h, busy_h, tokens, _ = window(start, now)
    *_, all_time_value = window(0, now)
    elapsed = (now - start) / 3600
    return Board(
        month=datetime.fromtimestamp(now).strftime("%Y-%m"),
        elapsed_hours=elapsed,
        train_hours=train_h,
        serve_hours=serve_h,
        idle_hours=max(0.0, elapsed - busy_h),
        tokens_served=tokens,
        rental_equivalent=busy_h * rates.hourly_rate,
        displaced_spend=tokens / 1e6 * rates.price_per_million_tokens,
        value_to_date=all_time_value,
        hardware_cost=rates.hardware_cost,
    )


def render(board: Board, rates: Scoreboard) -> str:
    return "\n".join(
        [
            f"flywheel scoreboard, {board.month} to date ({board.elapsed_hours:.1f} h elapsed)",
            f"  train hours            {board.train_hours:10.2f}",
            f"  serve hours            {board.serve_hours:10.2f}",
            f"  idle hours             {board.idle_hours:10.2f}",
            f"  tokens served          {board.tokens_served:10,d}",
            f"  rental equivalent      ${board.rental_equivalent:9,.2f}"
            f"   (busy hours x ${rates.hourly_rate}/h)",
            f"  displaced inference    ${board.displaced_spend:9,.2f}"
            f"   (tokens x ${rates.price_per_million_tokens}/M)",
            f"  payback, all time      ${board.value_to_date:9,.2f} of "
            f"${board.hardware_cost:,.0f} ({board.payback:.1%})",
        ]
    )
