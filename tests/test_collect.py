import json
from pathlib import Path

from conftest import write_jsonl

from flywheel.config import FileSource, Judge, TrafficEval
from flywheel.datasets import load_version
from flywheel.evalset import held_out_traffic, in_traffic_fraction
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


def holdout(size):
    return TrafficEval(
        fraction=1.0, size=size, judge=Judge(base_url="http://127.0.0.1:9/v1", model="j")
    )


def served(ctx, day, questions):
    write_jsonl(
        traffic_dir(ctx.config) / f"{day}.jsonl",
        [
            {
                "ts": i,
                "request": {"messages": [{"role": "user", "content": q}]},
                "response": {"choices": [{"message": {"content": "Some answer."}}]},
            }
            for i, q in enumerate(questions)
        ],
    )


def collected_inputs(ctx):
    rows = load_version(ctx.registry.latest_dataset("smoke", "collected")["path"])
    return {ctx.task.input_text(r) for r in rows}


def held_inputs(ctx):
    return {ctx.task.input_text(r) for r in held_out_traffic(ctx.config, ctx.registry)}


def test_traffic_eval_holds_out_new_traffic_until_full(ctx):
    ctx.config.traffic_eval = holdout(2)
    served(ctx, "2026-12-05", ["Is jade green?", "Is coal black?", "Is snow white?"])
    collect(ctx)
    held = held_inputs(ctx)
    assert held == {"Is jade green?", "Is coal black?"}
    assert not held & collected_inputs(ctx)
    assert "Is snow white?" in collected_inputs(ctx)


def test_a_full_traffic_eval_set_is_frozen(ctx):
    ctx.config.traffic_eval = holdout(2)
    served(ctx, "2026-12-05", ["Is jade green?", "Is coal black?"])
    collect(ctx)
    first = ctx.registry.latest_dataset("smoke", "traffic-eval")["hash"]
    served(ctx, "2026-12-06", ["Is snow white?"])
    collect(ctx)
    assert ctx.registry.latest_dataset("smoke", "traffic-eval")["hash"] == first
    assert "Is snow white?" in collected_inputs(ctx)
    assert not held_inputs(ctx) & collected_inputs(ctx)


def test_a_prompt_already_in_training_is_never_held_out(ctx):
    served(ctx, "2026-12-05", ["Is jade green?"])
    collect(ctx)  # jade reaches training before the traffic eval exists
    ctx.config.traffic_eval = holdout(5)
    served(ctx, "2026-12-06", ["Is coal black?"])
    collect(ctx)
    assert held_inputs(ctx) == {"Is coal black?"}
    assert "Is jade green?" in collected_inputs(ctx)


def test_a_file_row_with_a_held_out_prompt_is_dropped(ctx, tmp_path):
    ctx.config.traffic_eval = holdout(5)
    served(ctx, "2026-12-05", ["Is jade green?"])
    collect(ctx)
    extra = write_jsonl(
        tmp_path / "extra.jsonl",
        [
            {
                "messages": [
                    {"role": "user", "content": "Is jade green?"},
                    {"role": "assistant", "content": "Yes."},
                ]
            }
        ],
    )
    ctx.config.sources.append(FileSource(type="file", path=extra))
    collect(ctx)
    assert held_inputs(ctx) == {"Is jade green?"}
    assert "Is jade green?" not in collected_inputs(ctx)


def test_without_traffic_eval_all_traffic_trains(ctx):
    served(ctx, "2026-12-05", ["Is jade green?"])
    collect(ctx)
    assert ctx.registry.latest_dataset("smoke", "traffic-eval") is None
    assert "Is jade green?" in collected_inputs(ctx)


def test_traffic_fraction_is_a_stable_share_of_keys():
    keys = [f"{i:024x}"[::-1] for i in range(2000)]
    share = sum(in_traffic_fraction(k, 0.1) for k in keys) / len(keys)
    assert 0.07 < share < 0.13
    assert [in_traffic_fraction(k, 0.1) for k in keys] == [
        in_traffic_fraction(k, 0.1) for k in keys
    ]
