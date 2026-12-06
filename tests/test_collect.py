import json
from pathlib import Path

from conftest import write_jsonl

from flywheel.datasets import load_version
from flywheel.sources import traffic_dir
from flywheel.stages.collect import collect


def test_collect_drops_eval_rows_and_versions_the_rest(ctx):
    result = collect(ctx)
    assert result["created"]
    # 14 train rows plus one eval row planted in the train file
    assert result["rows"] == 14
    assert result["dropped"] == {"eval_overlap": 1}
    path = ctx.registry.latest_dataset("smoke", "collected")["path"]
    rows = load_version(path)
    eval_keys = {
        ctx.task.key(ctx.task.normalize(json.loads(line)))
        for line in ctx.config.eval.path.read_text().splitlines()
    }
    assert not eval_keys & {ctx.task.key(r) for r in rows}
    manifest = json.loads(Path(path, "manifest.json").read_text())
    assert manifest["labeled"] == 13
    assert manifest["sources"][0]["sha256"]


def test_collect_is_idempotent(ctx):
    first = collect(ctx)
    second = collect(ctx)
    assert second["dataset"] == first["dataset"] and not second["created"]


def test_collect_ingests_served_traffic(ctx):
    base = collect(ctx)
    write_jsonl(
        traffic_dir(ctx.config) / "2026-12-05.jsonl",
        [
            {
                "ts": 1,
                "request": {"messages": [{"role": "user", "content": "What color is jade?"}]},
                "response": {"choices": [{"message": {"content": "Green."}}]},
            }
        ],
    )
    after = collect(ctx)
    assert after["rows"] == base["rows"] + 1 and after["dataset"] != base["dataset"]


def test_duplicates_keep_the_labeled_copy(ctx, tmp_path):
    q = [
        {"role": "system", "content": "Answer in one short sentence."},
        {"role": "user", "content": "What color is a ripe banana?"},
    ]
    extra = write_jsonl(tmp_path / "extra.jsonl", [{"messages": q}])
    from flywheel.config import FileSource

    ctx.config.sources.insert(0, FileSource(type="file", path=extra))
    result = collect(ctx)
    assert result["dropped"]["duplicate"] == 1
    rows = load_version(ctx.registry.latest_dataset("smoke", "collected")["path"])
    banana = [r for r in rows if "banana" in ctx.task.input_text(r)]
    assert len(banana) == 1 and ctx.task.is_labeled(banana[0])


def test_collect_records_stage_times(ctx):
    collect(ctx)
    runs = ctx.registry.query("SELECT * FROM stage_runs")
    assert [r["stage"] for r in runs] == ["collect"]
    assert runs[0]["status"] == "succeeded" and runs[0]["ended"] >= runs[0]["started"]
