from flywheel.datasets import content_hash, load_version, save_version


def test_hash_ignores_row_order():
    a, b = {"x": 1}, {"y": [2, 3]}
    assert content_hash([a, b]) == content_hash([b, a])
    assert content_hash([a]) != content_hash([a, b])


def test_save_version_is_idempotent(tmp_path):
    rows = [{"x": 2}, {"x": 1}]
    h1, path, created = save_version(tmp_path, "collected", rows, {"note": "first"})
    assert created
    assert load_version(path) == [{"x": 1}, {"x": 2}]
    h2, _, created_again = save_version(tmp_path, "collected", list(reversed(rows)), {})
    assert h2 == h1 and not created_again
