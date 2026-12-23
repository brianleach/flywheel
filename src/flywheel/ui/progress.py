"""How far a training run is, from the tail of its train.log.

Log lines carry no times. The file's modification time is the time of its
last line, so a step's time is known only when its line is the last one: the
reader keeps those (step, time) pairs as it sees them, and adds the last torch
checkpoint, whose step and time are on disk. Time left comes from those pairs
and nothing else.
"""

import os
import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path

TAIL_BYTES = 64 * 1024
MIN_STEPS = 3
"""Steps the observed pairs must span before there is an estimate."""
STALLED_STEPS = 5
"""Step times without progress after which the estimate is withdrawn."""

TORCH_START = re.compile(r"train rows \d+ ")
TORCH_RESUME = re.compile(r"resuming after step (\d+)/(\d+)$")
TORCH_STEP = re.compile(r'\{"step": (\d+), "steps": (\d+), "loss": [^{}]*\}$')
MLX_STEP = re.compile(r"\s*(\d+)\s+(?:val\s+)?\d+\.\d+\s|Iter (\d+):")


@dataclass
class Position:
    step: int | None = None
    total: int | None = None
    timed: bool = False
    """The step's line is the last in the file, so the file's time is its time."""


@dataclass
class Progress:
    step: int | None = None
    total: int | None = None
    written: float | None = None
    left: float | None = None
    """Estimated seconds left, or None while there is too little to go on."""
    stalled: bool = False


def tail(path: Path) -> tuple[list[str], bool, os.stat_result]:
    """The complete lines at the end of a file, and whether it ends in one."""
    stat = os.stat(path)
    start = max(0, stat.st_size - TAIL_BYTES)
    with open(path, "rb") as f:
        f.seek(start)
        data = f.read(stat.st_size - start)
    lines = data.split(b"\n")
    partial = lines.pop()
    if start:
        lines = lines[1:]
    return [line.decode(errors="replace") for line in lines], not partial, stat


def position(lines: list[str], backend: str, resumed: bool) -> Position:
    """The newest step in the lines. The log is appended to across attempts, so
    in a resumed run a step followed by other output is taken as the earlier
    attempt's: the new one is still loading."""
    at = Position()
    other = False
    for line in lines:
        if backend == "mlx":
            if m := MLX_STEP.match(line):
                at = Position(int(m[1] or m[2]), None, True)
                other = False
                continue
        elif m := TORCH_STEP.match(line):
            at = Position(int(m[1]), int(m[2]), True)
            other = False
            continue
        elif m := TORCH_RESUME.match(line):
            at = Position(int(m[1]), int(m[2]))
            other = False
            continue
        elif TORCH_START.match(line):
            at = Position()
        at.timed = False
        if line.strip() and not line.startswith("done: "):
            other = True
    return Position() if resumed and other else at


class ProgressReader:
    """One train stage's progress. Make a new one for each stage run, so steps
    from an earlier attempt never enter the step time."""

    def __init__(self, run_dir: Path, backend: str, steps: int | None, save_steps: int | None,
                 started: float, resumed: bool):  # fmt: skip
        self.run_dir = run_dir
        self.backend = backend
        self.steps = steps
        self.save_steps = save_steps
        self.started = started
        self.resumed = resumed
        self.seen: tuple | None = None
        self.at = Position()
        self.pairs: deque[tuple[int, float]] = deque(maxlen=20)

    def read(self, now: float) -> Progress:
        path = self.run_dir / "train.log"
        try:
            stat = os.stat(path)
            if stat.st_mtime < self.started:
                return Progress(total=self.steps)
            if (stat.st_size, stat.st_mtime_ns) != self.seen:
                lines, whole, stat = tail(path)
                self.at = position(lines, self.backend, self.resumed)
                self.seen = (stat.st_size, stat.st_mtime_ns)
                if self.at.timed and whole:
                    self._add(self.at.step, stat.st_mtime)
        except OSError:
            return Progress(total=self.steps)
        step, total = self.at.step, self.steps or self.at.total
        if step is None:
            return Progress(total=total)
        per_step = self._seconds_per_step()
        waited = max(0.0, now - stat.st_mtime)
        stalled = per_step is not None and waited > STALLED_STEPS * per_step
        left = None
        if per_step is not None and total and step < total and not stalled:
            left = (total - step) * per_step - min(waited, per_step)
        return Progress(step, total, stat.st_mtime, left, stalled and step != total)

    def _add(self, step: int, when: float) -> None:
        if self.pairs and step < self.pairs[-1][0]:
            self.pairs.clear()
        if not self.pairs or step > self.pairs[-1][0]:
            self.pairs.append((step, when))

    def _seconds_per_step(self) -> float | None:
        if not self.pairs:
            return None
        last = self.pairs[-1]
        first = min([self.pairs[0], *self._checkpoint(last)])
        if last[0] - first[0] < MIN_STEPS:
            return None
        return (last[1] - first[1]) / (last[0] - first[0])

    def _checkpoint(self, last: tuple[int, float]) -> list[tuple[int, float]]:
        """The torch worker writes resume.pt after every save_steps steps."""
        if not self.save_steps:
            return []
        step = last[0] // self.save_steps * self.save_steps
        try:
            when = (self.run_dir / "resume.pt").stat().st_mtime
        except OSError:
            return []
        return [(step, when)] if step and self.started <= when < last[1] else []
