from conftest import write_jsonl

from flywheel.config import FileSource
from flywheel.stages.collect import collect


def test_unparseable_rows_are_counted_as_invalid(ctx, tmp_path):
    extra = write_jsonl(tmp_path / "extra.jsonl", [{}, {"messages": []}])
    ctx.config.sources.append(FileSource(type="file", path=extra))
    result = collect(ctx)
    assert result["dropped"] == {"eval_overlap": 1, "invalid": 2}
    assert result["rows"] == 14
