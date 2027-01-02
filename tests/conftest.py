import json
import shutil
from pathlib import Path

import pytest
import yaml

from flywheel import backends
from flywheel.config import load_config
from flywheel.stages import Context

FIXTURES = Path(__file__).parent / "fixtures"
SMOKE = Path(__file__).parent.parent / "configs" / "smoke.yaml"


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


@pytest.fixture(autouse=True)
def idle_gpu(tmp_path, monkeypatch):
    """Unit tests must pass while this machine's own GPU is busy."""
    monkeypatch.setattr(backends, "KFD_PROCESSES", tmp_path / "kfd")


@pytest.fixture
def make_config(tmp_path):
    """A copy of the smoke config rooted in tmp_path, with overrides."""

    def make(**overrides):
        raw = yaml.safe_load(SMOKE.read_text())
        (tmp_path / "configs").mkdir(exist_ok=True)
        shutil.copytree(FIXTURES, tmp_path / "tests" / "fixtures", dirs_exist_ok=True)
        for key, value in overrides.items():
            target = raw
            *parents, leaf = key.split(".")
            for p in parents:
                target = target.setdefault(p, {})
            target[leaf] = value
        path = tmp_path / "configs" / f"{raw['name']}.yaml"
        path.write_text(yaml.safe_dump(raw))
        return load_config(path)

    return make


@pytest.fixture
def ctx(make_config):
    lines = []
    context = Context.from_config(make_config(), log=lines.append)
    context.lines = lines
    return context
