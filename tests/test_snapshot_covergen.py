"""What a running serve stage reports as its session reference."""

import sqlite3

from flywheel.ui.snapshot import ModelReader, ReadOnlyRegistry


def test_running_serve_names_the_newest_open_session(tmp_path, make_config):
    cfg = make_config()
    db = tmp_path / "registry.sqlite"
    con = sqlite3.connect(db)
    con.execute(
        "CREATE TABLE serve_sessions (id INTEGER PRIMARY KEY, model TEXT, ref TEXT, "
        "started REAL, ended REAL)"
    )
    con.executemany(
        "INSERT INTO serve_sessions (model, ref, started, ended) VALUES (?, ?, ?, ?)",
        [
            (cfg.name, "earlier", 90.0, None),
            (cfg.name, "older", 100.0, None),
            (cfg.name, "current", 105.0, None),
            ("other-model", "theirs", 110.0, None),
            (cfg.name, "closed", 120.0, 150.0),
        ],
    )
    con.commit()
    con.close()

    reader = ModelReader(tmp_path / "a.yaml")
    reader.config = cfg
    reg = ReadOnlyRegistry(db)

    out = reader._running(reg, {"id": 1, "stage": "serve", "started": 100.0}, "running", 200.0)
    assert (out.stage, out.state, out.started, out.run) == ("serve", "running", 100.0, "current")

    later = reader._running(reg, {"id": 2, "stage": "serve", "started": 500.0}, "running", 600.0)
    assert later.run is None


def test_past_run_with_unreadable_details_reads_as_finished(tmp_path):
    reader = ModelReader(tmp_path / "a.yaml")

    out = reader._past(
        {
            "stage": "train",
            "status": "succeeded",
            "started": 1.0,
            "ended": 2.0,
            "details": "{not json",
        }
    )
    assert (out.stage, out.started, out.ended, out.result, out.ok) == (
        "train",
        1.0,
        2.0,
        "Finished",
        True,
    )


def test_traffic_count_skips_unchanged_files_and_rereads_a_truncated_one(tmp_path):
    from flywheel.ui.snapshot import TrafficCount

    class Task:
        def from_traffic(self, record):
            return record["prompt"]

        def key(self, row):
            return row

    directory = tmp_path / "traffic"
    directory.mkdir()
    path = directory / "a.jsonl"
    path.write_text('{"prompt": "a"}\n{"prompt": "b"}\n')

    count = TrafficCount(directory, Task())
    assert count.read() == 2

    # Nothing changed on disk, so the file is skipped and the held total stands.
    count.total = 99
    assert count.read() == 99

    # Truncated below the last offset: the file is read again from the start.
    path.write_text('{"prompt": "c"}\n')
    assert count.read() == 1


def test_read_reports_an_unexpected_failure_without_details(tmp_path, make_config, monkeypatch):
    cfg = make_config()
    cfg.db_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.db_path.touch()
    path = tmp_path / "a.yaml"
    path.write_text("")

    reader = ModelReader(path)
    reader.config = cfg
    stat = reader.path.stat()
    reader.config_seen = (stat.st_size, stat.st_mtime_ns)

    def boom(now, processes, timers):
        raise ValueError("prompt text and /some/private/path")

    monkeypatch.setattr(reader, "_view", boom)

    view = reader.read(1000.0, [], [])
    assert (view.name, view.problem) == (cfg.name, "This model cannot be shown (ValueError).")
    assert view.running == []
    assert reader.last is None


def test_training_ignores_a_run_whose_data_directory_is_gone(tmp_path, make_config):
    cfg = make_config()
    db = tmp_path / "runs.sqlite"
    kept = tmp_path / "kept"
    (kept / "data").mkdir(parents=True)
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE runs (id TEXT PRIMARY KEY, model TEXT, status TEXT, path TEXT)")
    con.executemany(
        "INSERT INTO runs (id, model, status, path) VALUES (?, ?, ?, ?)",
        [
            ("gone", cfg.name, "running", str(tmp_path / "missing")),
            ("kept", cfg.name, "running", str(kept)),
            ("other", "other-model", "running", str(kept)),
        ],
    )
    con.commit()
    con.close()

    reader = ModelReader(tmp_path / "a.yaml")
    reader.config = cfg
    reg = ReadOnlyRegistry(db)

    run = reader._training(reg, {"id": 1, "stage": "train", "started": 0.0})
    assert (run["id"], run["path"]) == ("kept", str(kept))


def test_traffic_count_forgets_a_deleted_file(tmp_path, make_config, monkeypatch):
    class Task:
        @staticmethod
        def from_traffic(record):
            return record.get("prompt")

        @staticmethod
        def key(row):
            return row

    cfg = make_config()
    directory = tmp_path / "traffic"
    directory.mkdir()
    monkeypatch.setattr("flywheel.ui.snapshot.load_config", lambda path: cfg)
    monkeypatch.setattr("flywheel.ui.snapshot.traffic_dir", lambda config: directory)
    monkeypatch.setattr("flywheel.ui.snapshot.get_task", lambda task: Task)

    config_path = tmp_path / "a.yaml"
    config_path.write_text("name: m\n")
    reader = ModelReader(config_path)
    reader._load()
    count = reader.traffic

    one = directory / "one.jsonl"
    two = directory / "two.jsonl"
    one.write_text('{"prompt": "a"}\n{"prompt": "b"}\n')
    two.write_text('{"prompt": "c"}\n')
    assert count.read() == 3

    two.unlink()
    assert count.read() == 2
    assert set(count.files) == {one}
