"""Source adapters: each yields (raw record, origin) pairs for collect."""

from collections.abc import Iterator
from pathlib import Path

from flywheel.config import Config, FileSource, TrafficSource
from flywheel.datasets import read_jsonl
from flywheel.tasks.base import Task


def traffic_dir(config: Config) -> Path:
    return config.runs_dir / "traffic"


def file_rows(source: FileSource, task: Task) -> Iterator[tuple[dict | None, str]]:
    path = source.path
    if path.is_dir():
        files = sorted(path.rglob("*.jsonl"))
    elif path.exists():
        files = [path]
    else:
        raise FileNotFoundError(f"source {path} does not exist")
    for f in files:
        for raw in read_jsonl(f):
            yield task.normalize(raw), str(f)


def traffic_rows(config: Config, task: Task) -> Iterator[tuple[dict | None, str]]:
    for f in sorted(traffic_dir(config).glob("*.jsonl")):
        for record in read_jsonl(f):
            if record.get("probe"):
                continue
            yield task.from_traffic(record), str(f)


def iter_source(source, config: Config, task: Task):
    if isinstance(source, FileSource):
        return file_rows(source, task)
    if isinstance(source, TrafficSource):
        return traffic_rows(config, task)
    raise TypeError(f"no adapter for {source!r}")
