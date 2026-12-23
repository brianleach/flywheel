"""What the jobs page shows, read from the config, the registry, the trainer
log and the traffic files. Only counts, names, scores and times leave this
module: no prompt, answer, label, note, path or error message."""

import json
import re
import shlex
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path

from flywheel.config import Config, load_config
from flywheel.registry import Registry
from flywheel.sources import traffic_dir
from flywheel.tasks import get_task
from flywheel.ui import host
from flywheel.ui.progress import Progress, ProgressReader

PAST_RUNS = 40
START_SLACK_S = 2.0
"""ps gives process ages in whole seconds."""

ERROR_TYPE = re.compile(r"([A-Za-z_][A-Za-z0-9_]{0,60})\(")
STOPPED = {"SystemExit", "KeyboardInterrupt"}


class ReadOnlyRegistry(Registry):
    """The registry's queries over a connection that cannot write. The parent
    constructor is skipped on purpose: it creates the file and its tables."""

    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def _conn(self):
        db = sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True, timeout=1)
        db.row_factory = sqlite3.Row
        try:
            yield db
        finally:
            db.close()


@dataclass
class Running:
    stage: str
    state: str
    """running, stopped (its process is gone) or unknown (ps cannot say)."""
    started: float
    run: str | None = None
    progress: Progress | None = None


@dataclass
class Past:
    stage: str
    started: float
    ended: float | None
    result: str
    ok: bool


@dataclass
class Result:
    run: str
    champion: str
    when: float
    state: str
    """waiting, approved, declined, rejected or outdated."""
    candidate_score: float | None
    champion_score: float | None
    delta: float | None
    interval: list[float] | None
    margin: float | None
    metric: str | None
    traffic: dict | None
    command: str | None = None


@dataclass
class View:
    name: str
    problem: str | None = None
    running: list[Running] = field(default_factory=list)
    in_cycle: bool = False
    timers: list[host.Timer] = field(default_factory=list)
    past: list[Past] = field(default_factory=list)
    champion: str | None = None
    champion_since: float | None = None
    results: list[Result] = field(default_factory=list)
    prompts: int | None = None
    held_out: tuple[int, int] | None = None
    """Rows the traffic eval has, and the fewest it needs."""


def parsed(text: str | None) -> dict:
    try:
        value = json.loads(text or "{}")
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def error_type(details: dict) -> str | None:
    """The class name at the front of a recorded repr, never what follows it."""
    m = ERROR_TYPE.match(str(details.get("error", "")))
    return m[1] if m else None


class TrafficCount:
    """Distinct logged prompts, probes left out, keyed the way collect keys
    them. Each file is read once; later reads start where the last one ended."""

    def __init__(self, directory: Path, task):
        self.directory = directory
        self.task = task
        self.files: dict[Path, tuple[int, int, int, set[str]]] = {}
        self.total = 0

    def read(self) -> int:
        changed = False
        paths = sorted(self.directory.glob("*.jsonl"))
        for path in paths:
            stat = path.stat()
            size, mtime, offset, keys = self.files.get(path, (0, 0, 0, set()))
            if (stat.st_size, stat.st_mtime_ns) == (size, mtime):
                continue
            if stat.st_size < offset:
                offset, keys = 0, set()
            offset = self._append(path, offset, keys)
            self.files[path] = (stat.st_size, stat.st_mtime_ns, offset, keys)
            changed = True
        for path in self.files.keys() - set(paths):
            del self.files[path]
            changed = True
        if changed:
            self.total = len(set().union(*(f[3] for f in self.files.values())))
        return self.total

    def _append(self, path: Path, offset: int, keys: set[str]) -> int:
        with open(path, "rb") as f:
            f.seek(offset)
            for line in f:
                if not line.endswith(b"\n"):
                    break
                offset += len(line)
                if key := self._key(line):
                    keys.add(key)
        return offset

    def _key(self, line: bytes) -> str | None:
        try:
            record = json.loads(line)
            if record.get("probe"):
                return None
            row = self.task.from_traffic(record)
        except (ValueError, TypeError, AttributeError, LookupError):
            return None
        return self.task.key(row) if row else None


class ModelReader:
    """One config's part of the page. A problem here never reaches the others."""

    def __init__(self, path: Path):
        self.path = path.expanduser().resolve()
        self.config: Config | None = None
        self.config_seen: tuple | None = None
        self.traffic: TrafficCount | None = None
        self.trainers: dict[int, ProgressReader] = {}
        self.last: View | None = None

    def read(
        self, now: float, processes: list[host.Process] | None, timers: list[host.Timer]
    ) -> View:
        try:
            self._load()
        except Exception as e:
            return View(
                self.path.stem, f"This config cannot be read ({type(e).__name__}): {self.path.name}"
            )
        name = self.config.name
        if not self.config.db_path.exists():
            return View(name, "Nothing has run yet: there is no registry for this model.")
        try:
            self.last = self._view(now, processes, timers)
        except sqlite3.Error as e:
            if getattr(e, "sqlite_errorcode", 0) & 0xFF in {
                sqlite3.SQLITE_BUSY,
                sqlite3.SQLITE_LOCKED,
            }:
                busy = "The registry is busy right now."
                if self.last is None:
                    return View(name, busy)
                return replace(self.last, problem=f"{busy} This is what it held a moment ago.")
            return View(name, f"The registry cannot be read ({type(e).__name__}).")
        except Exception as e:
            return View(name, f"This model cannot be shown ({type(e).__name__}).")
        return self.last

    def _load(self) -> None:
        stat = self.path.stat()
        seen = (stat.st_size, stat.st_mtime_ns)
        if seen != self.config_seen:
            self.config = load_config(self.path)
            self.traffic = TrafficCount(traffic_dir(self.config), get_task(self.config.task))
            self.last = None
            self.config_seen = seen

    def _view(self, now, processes, timers) -> View:
        cfg = self.config
        reg = ReadOnlyRegistry(cfg.db_path)
        rows = reg.query(
            "SELECT * FROM stage_runs WHERE model=? ORDER BY id DESC LIMIT ?", (cfg.name, PAST_RUNS)
        )
        open_rows = reg.query(
            "SELECT * FROM stage_runs WHERE model=? AND status='running' ORDER BY id DESC",
            (cfg.name,),
        )
        states = {r["id"]: self._state(r, processes) for r in open_rows}
        newest = rows[0]["id"] if rows else None
        running = [
            self._running(reg, r, states[r["id"]], now)
            for r in open_rows
            if states[r["id"]] != "stopped" or r["id"] == newest
        ]
        self.trainers = {i: t for i, t in self.trainers.items() if states.get(i) == "running"}
        champion = reg.champion(cfg.name)
        since = reg.query("SELECT MAX(since) AS since FROM champions WHERE model=?", (cfg.name,))
        held = None
        if cfg.traffic_eval is not None:
            latest = reg.latest_dataset(cfg.name, "traffic-eval")
            held = (latest["rows"] if latest else 0, cfg.traffic_eval.min_rows)
        sent_away = cfg.serve.log.sink is not None or not cfg.serve.log.enabled
        return View(
            name=cfg.name,
            running=running,
            in_cycle=any(
                host.job_stage(p.command) == "all" and host.names_config(p.command, self.path)
                for p in processes or []
            ),
            timers=[t for t in timers if host.names_config(t.command, self.path)],
            past=[self._past(r) for r in rows if states.get(r["id"]) in {None, "stopped"}],
            champion=champion,
            champion_since=since[0]["since"],
            results=self._results(reg.decisions(cfg.name), champion),
            prompts=None if sent_away else self.traffic.read(),
            held_out=held,
        )

    def _state(self, row, processes: list[host.Process] | None) -> str:
        """Whether the process behind an open stage row is alive. Only train and
        serve write a pidfile, so the other stages are matched by command line.
        A process younger than the row cannot own it: that rules out a pid
        reused after a crash and a later run of the same command."""
        if processes is None:
            return "unknown"
        pid = None
        if row["stage"] in {"train", "serve"}:
            try:
                text = (self.config.runs_dir / f"{row['stage']}.pid").read_text()
                pid = int(text.split()[0])
            except (OSError, ValueError, IndexError):
                pass
        for p in processes:
            if p.started > row["started"] + START_SLACK_S:
                continue
            if p.pid == pid:
                return "running"
            stage = host.job_stage(p.command)
            if stage in {"all", row["stage"]} and host.names_config(p.command, self.path):
                return "running"
        return "stopped"

    def _running(self, reg: Registry, row, state: str, now: float) -> Running:
        out = Running(row["stage"], state, row["started"])
        if row["stage"] == "serve":
            sessions = reg.query(
                "SELECT ref FROM serve_sessions WHERE model=? AND ended IS NULL AND started>=? "
                "ORDER BY id DESC LIMIT 1",
                (self.config.name, row["started"]),
            )
            out.run = sessions[0]["ref"] if sessions else None
        elif row["stage"] == "gate":
            latest = reg.latest_run(self.config.name)
            out.run = latest["id"] if latest else None
        elif row["stage"] == "train" and (run := self._training(reg, row)):
            out.run = run["id"]
            if state != "stopped":
                out.progress = self._trainer(row, run).read(now)
        return out

    def _training(self, reg: Registry, row):
        """The run this train stage is on. A power cut can leave an older run
        marked running too, so take the one whose data was written last, and
        only if this stage wrote it."""

        def written(run) -> float:
            try:
                return (Path(run["path"]) / "data").stat().st_mtime
            except OSError:
                return 0.0

        runs = reg.query(
            "SELECT * FROM runs WHERE model=? AND status='running'", (self.config.name,)
        )
        run = max(runs, key=written, default=None)
        return run if run is not None and written(run) >= row["started"] else None

    def _trainer(self, row, run) -> ProgressReader:
        if row["id"] not in self.trainers:
            params = parsed(run["params"])
            hp = (params.get("train") or {}).get("hyperparameters") or {}
            self.trainers[row["id"]] = ProgressReader(
                Path(run["path"]),
                run["backend"],
                params.get("steps"),
                hp.get("save_steps"),
                row["started"],
                resumed=run["created"] < row["started"],
            )
        return self.trainers[row["id"]]

    def _past(self, row) -> Past:
        details = parsed(row["details"])
        ok = row["status"] == "succeeded"
        if row["status"] == "running":
            result = "Stopped without finishing"
        elif rejected := details.get("paused_after"):
            result = f"Paused: the last {rejected} candidates were rejected"
        elif ok:
            nothing = details.get("skipped") or details.get("repeat")
            result = (
                "Nothing new to do"
                if nothing or details.get("action") == "is_champion"
                else "Finished"
            )
        else:
            kind = error_type(details)
            stopped = "Stopped early" if kind in STOPPED else "Failed"
            result = f"{stopped} ({kind or 'unknown error'})"
        return Past(row["stage"], row["started"], row["ended"], result, ok)

    def _results(self, decisions: list, champion: str) -> list[Result]:
        """Newest first, anything waiting for approval on top."""
        out = []
        for i, d in enumerate(decisions):
            if d["action"] not in {"pending_approval", "rejected"}:
                continue
            later = [
                x["action"]
                for x in decisions[i + 1 :]
                if (x["run"], x["champion"]) == (d["run"], d["champion"])
                and x["action"] != "rolled_back"
            ]
            state = "rejected"
            if d["action"] == "pending_approval":
                state = "waiting" if d["champion"] == champion else "outdated"
                if later:
                    state = later[0] if later[0] in {"approved", "declined"} else "outdated"
            details = parsed(d["details"] if "details" in d.keys() else None)  # noqa: SIM118
            delta = details.get("delta")
            if delta is None and None not in (d["candidate_score"], d["champion_score"]):
                delta = d["candidate_score"] - d["champion_score"]
            out.append(
                Result(
                    run=d["run"],
                    champion=d["champion"],
                    when=d["created"],
                    state=state,
                    candidate_score=d["candidate_score"],
                    champion_score=d["champion_score"],
                    delta=delta,
                    interval=details.get("interval"),
                    margin=d["margin"],
                    metric=details.get("metric"),
                    traffic=details.get("traffic"),
                    command=f"flywheel promote {shlex.quote(d['run'])} "
                    f"-c {shlex.quote(str(self.path))} --approve"
                    if state == "waiting"
                    else None,
                )
            )
        return sorted(reversed(out), key=lambda r: r.state != "waiting")


class Monitor:
    def __init__(self, configs: list[Path], timer_units: list[str]):
        self.models = [ModelReader(p) for p in configs]
        self.timers = host.Timers(timer_units)

    def read(self, now: float) -> list[View]:
        processes = host.processes(now)
        timers = self.timers.read(now)
        return [m.read(now, processes, timers) for m in self.models]
