"""The run registry: one SQLite file holding datasets, stage runs, training
runs, gate decisions, champions and serve sessions. No server, no ORM."""

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets (
    hash TEXT NOT NULL, model TEXT NOT NULL, kind TEXT NOT NULL,
    path TEXT NOT NULL, rows INTEGER NOT NULL, parent TEXT,
    created REAL NOT NULL, PRIMARY KEY (model, kind, hash)
);
CREATE TABLE IF NOT EXISTS stage_runs (
    id INTEGER PRIMARY KEY, model TEXT NOT NULL, stage TEXT NOT NULL,
    status TEXT NOT NULL, started REAL NOT NULL, ended REAL, details TEXT
);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY, model TEXT NOT NULL, dataset TEXT NOT NULL,
    backend TEXT NOT NULL, status TEXT NOT NULL, path TEXT NOT NULL,
    params TEXT NOT NULL, metrics TEXT, created REAL NOT NULL, finished REAL
);
CREATE TABLE IF NOT EXISTS scores (
    model TEXT NOT NULL, ref TEXT NOT NULL, eval_hash TEXT NOT NULL,
    metric TEXT NOT NULL, score REAL NOT NULL, n INTEGER NOT NULL,
    created REAL NOT NULL, PRIMARY KEY (model, ref, eval_hash, metric)
);
CREATE TABLE IF NOT EXISTS gate_decisions (
    id INTEGER PRIMARY KEY, model TEXT NOT NULL, run TEXT NOT NULL,
    champion TEXT NOT NULL, candidate_score REAL, champion_score REAL,
    margin REAL, passed INTEGER NOT NULL, action TEXT NOT NULL,
    note TEXT, created REAL NOT NULL, details TEXT
);
CREATE TABLE IF NOT EXISTS champions (
    model TEXT NOT NULL, ref TEXT NOT NULL, since REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS serve_sessions (
    id INTEGER PRIMARY KEY, model TEXT NOT NULL, ref TEXT NOT NULL,
    started REAL NOT NULL, ended REAL, requests INTEGER NOT NULL DEFAULT 0,
    prompt_tokens INTEGER NOT NULL DEFAULT 0, completion_tokens INTEGER NOT NULL DEFAULT 0
);
"""

BASE = "base"
"""The champion ref before any run is promoted: the untuned base model."""


class Registry:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as db:
            db.executescript(SCHEMA)
            columns = {r["name"] for r in db.execute("PRAGMA table_info(gate_decisions)")}
            if "details" not in columns:
                db.execute("ALTER TABLE gate_decisions ADD COLUMN details TEXT")

    @contextmanager
    def _conn(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            yield db
            db.commit()
        finally:
            db.close()

    def execute(self, sql: str, args: tuple = ()) -> int | None:
        with self._conn() as db:
            return db.execute(sql, args).lastrowid

    def query(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        with self._conn() as db:
            return db.execute(sql, args).fetchall()

    # datasets

    def add_dataset(self, model, kind, hash_, path, rows, parent=None) -> None:
        self.execute(
            "INSERT OR REPLACE INTO datasets VALUES (?,?,?,?,?,?,?)",
            (hash_, model, kind, str(path), rows, parent, time.time()),
        )

    def get_dataset(self, model, kind, hash_) -> sqlite3.Row | None:
        rows = self.query(
            "SELECT * FROM datasets WHERE model=? AND kind=? AND hash=?", (model, kind, hash_)
        )
        return rows[0] if rows else None

    def latest_dataset(self, model, kind) -> sqlite3.Row | None:
        rows = self.query(
            "SELECT * FROM datasets WHERE model=? AND kind=? ORDER BY created DESC, rowid DESC "
            "LIMIT 1",
            (model, kind),
        )
        return rows[0] if rows else None

    # stage runs: every stage records its start and end, which the scoreboard reads

    def start_stage(self, model, stage) -> int:
        return self.execute(
            "INSERT INTO stage_runs (model, stage, status, started) VALUES (?,?,?,?)",
            (model, stage, "running", time.time()),
        )

    def end_stage(self, stage_id, status, details=None) -> None:
        self.execute(
            "UPDATE stage_runs SET status=?, ended=?, details=? WHERE id=?",
            (status, time.time(), json.dumps(details or {}), stage_id),
        )

    # training runs

    def get_run(self, run_id) -> sqlite3.Row | None:
        rows = self.query("SELECT * FROM runs WHERE id=?", (run_id,))
        return rows[0] if rows else None

    def upsert_run(self, run_id, model, dataset, backend, status, path, params) -> None:
        self.execute(
            "INSERT INTO runs (id, model, dataset, backend, status, path, params, created) "
            "VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET status=excluded.status",
            (run_id, model, dataset, backend, status, str(path), json.dumps(params), time.time()),
        )

    def finish_run(self, run_id, status, metrics) -> None:
        self.execute(
            "UPDATE runs SET status=?, metrics=?, finished=? WHERE id=?",
            (status, json.dumps(metrics), time.time(), run_id),
        )

    def latest_run(self, model, status="succeeded") -> sqlite3.Row | None:
        rows = self.query(
            "SELECT * FROM runs WHERE model=? AND status=? ORDER BY finished DESC LIMIT 1",
            (model, status),
        )
        return rows[0] if rows else None

    # scores, gate and champions

    def put_score(self, model, ref, eval_hash, metric, score, n) -> None:
        self.execute(
            "INSERT OR REPLACE INTO scores VALUES (?,?,?,?,?,?,?)",
            (model, ref, eval_hash, metric, score, n, time.time()),
        )

    def record_decision(
        self, model, run, champion, cand, champ, margin, passed, action, note="", details=None
    ):
        return self.execute(
            "INSERT INTO gate_decisions (model, run, champion, candidate_score, champion_score, "
            "margin, passed, action, note, created, details) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                model, run, champion, cand, champ, margin, int(passed), action, note,
                time.time(), json.dumps(details) if details is not None else None,
            ),
        )  # fmt: skip

    def champions(self, model) -> list[str]:
        """Every ref made champion, oldest first."""
        rows = self.query("SELECT ref FROM champions WHERE model=? ORDER BY since, rowid", (model,))
        return [r["ref"] for r in rows]

    def decisions(self, model, run=None) -> list[sqlite3.Row]:
        if run is None:
            return self.query("SELECT * FROM gate_decisions WHERE model=? ORDER BY id", (model,))
        return self.query(
            "SELECT * FROM gate_decisions WHERE model=? AND run=? ORDER BY id", (model, run)
        )

    def champion(self, model) -> str:
        rows = self.query(
            "SELECT ref FROM champions WHERE model=? ORDER BY since DESC, rowid DESC LIMIT 1",
            (model,),
        )
        return rows[0]["ref"] if rows else BASE

    def set_champion(self, model, ref) -> None:
        self.execute("INSERT INTO champions VALUES (?,?,?)", (model, ref, time.time()))

    # serving

    def start_serve(self, model, ref) -> int:
        return self.execute(
            "INSERT INTO serve_sessions (model, ref, started) VALUES (?,?,?)",
            (model, ref, time.time()),
        )

    def add_served(self, session_id, prompt_tokens, completion_tokens) -> None:
        self.execute(
            "UPDATE serve_sessions SET requests=requests+1, prompt_tokens=prompt_tokens+?, "
            "completion_tokens=completion_tokens+? WHERE id=?",
            (prompt_tokens, completion_tokens, session_id),
        )

    def end_serve(self, session_id) -> None:
        self.execute("UPDATE serve_sessions SET ended=? WHERE id=?", (time.time(), session_id))
