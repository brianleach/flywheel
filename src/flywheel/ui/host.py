"""What this machine can say about flywheel jobs: which processes are alive
(ps) and when systemd user timers next fire. Command lines are only matched
here, never shown."""

import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

ETIME = re.compile(r"(?:(?:(\d+)-)?(\d+):)?(\d+):(\d+)")
TIMER_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9@:._-]*")
TIMER_CACHE_S = 60


@dataclass(frozen=True)
class Process:
    pid: int
    started: float
    command: str


@dataclass(frozen=True)
class Timer:
    name: str
    next: float
    command: str


def _output(command: list[str]) -> str | None:
    try:
        done = subprocess.run(
            command, capture_output=True, text=True, errors="replace", timeout=5, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout


def processes(now: float) -> list[Process] | None:
    """Every process, or None when ps cannot say."""
    out = _output(["ps", "-axww", "-o", "pid=,etime=,args="])
    if out is None:
        return None
    found = []
    for line in out.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3 and (m := ETIME.fullmatch(parts[1])):
            days, hours, minutes, seconds = (int(g or 0) for g in m.groups())
            age = ((days * 24 + hours) * 60 + minutes) * 60 + seconds
            found.append(Process(int(parts[0]), now - age, parts[2]))
    return found


def names_config(command: str, config: Path) -> bool:
    """Whether a command line has this config as a word. A relative path
    matches on its own parts, since the working directory is not known."""
    if config.name not in command:
        return False
    for word in re.split(r"[\s'\";=]+", command):
        if not word.endswith(config.name):
            continue
        parts = tuple(p for p in Path(word).parts if p != "..")
        if Path(word).is_absolute():
            if Path(word).resolve() == config:
                return True
        elif config.parts[-len(parts) :] == parts:
            return True
    return False


def job_stage(command: str) -> str | None:
    """The stage a `flywheel run` command line runs; "all" for night and
    drain; None for anything else."""
    if "flywheel" not in command:
        return None
    words = re.split(r"[\s'\";=]+", command)
    for i, word in enumerate(words[:-1]):
        if Path(word).name != "flywheel":
            continue
        if words[i + 1] in {"night", "drain"}:
            return "all"
        if words[i + 1] == "run":
            rest = words[i + 2 :]
            return rest[rest.index("--stage") + 1] if "--stage" in rest[:-1] else "all"
    return None


def timer_unit(name: str) -> str:
    if not TIMER_NAME.fullmatch(name):
        raise ValueError(f"{name!r} is not a timer name")
    return name if name.endswith(".timer") else f"{name}.timer"


class Timers:
    """The next start of each named systemd user timer. Empty without systemd."""

    def __init__(self, units: list[str]):
        self.units = units
        self.found: list[Timer] = []
        self.checked = float("-inf")

    def read(self, now: float) -> list[Timer]:
        if self.units and now - self.checked >= TIMER_CACHE_S:
            self.checked = now
            self.found = self._ask()
        return [t for t in self.found if t.next > now]

    def _ask(self) -> list[Timer]:
        systemctl = shutil.which("systemctl")
        if systemctl is None:
            return []
        out = _output(
            [systemctl, "--user", "list-timers", "--all", "--output=json", "--", *self.units]
        )
        try:
            rows = json.loads(out or "[]")
        except json.JSONDecodeError:
            return []
        timers = []
        for row in rows:
            if not row.get("next") or not row.get("activates"):
                continue
            command = _output(
                [systemctl, "--user", "show", "--property=ExecStart", "--", row["activates"]]
            )
            name = row["unit"].removesuffix(".timer")
            timers.append(Timer(name, row["next"] / 1e6, command or ""))
        return sorted(timers, key=lambda t: t.next)
