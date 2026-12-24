"""Single-stage dispatch in `run_stages`: one stage runs and nothing else."""

import pytest

from flywheel import pipeline


@pytest.fixture
def calls(monkeypatch):
    seen: list[str] = []
    for name in ("collect", "label", "train", "gate"):
        monkeypatch.setattr(pipeline, name, lambda ctx, _n=name: seen.append(_n))
    monkeypatch.setattr(
        pipeline,
        "serve",
        lambda ctx, seconds=None, check=False: seen.append(f"serve:{seconds}:{check}"),
    )
    return seen


def test_run_stages_serve_passes_serve_seconds(ctx, calls):
    pipeline.run_stages(ctx, "serve", serve_seconds=2.5)

    assert calls == ["serve:2.5:False"]


def test_run_stages_single_stage_runs_only_that_stage(ctx, calls):
    pipeline.run_stages(ctx, "train", serve_seconds=9.0)

    assert calls == ["train"]
