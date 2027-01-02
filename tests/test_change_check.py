import importlib.util
import random
import subprocess
import sys
from pathlib import Path

import pytest

from flywheel.config import load_config

ROOT = Path(__file__).parent.parent


@pytest.fixture(scope="module")
def prepare():
    path = ROOT / "examples/change-check/prepare.py"
    spec = importlib.util.spec_from_file_location("change_check_prepare", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up by name
    spec.loader.exec_module(module)
    return module


def commit(path, message, files, author="a"):
    for name, text in files.items():
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        (path / name).write_text(text)
    identity = ["-c", f"user.name={author}", "-c", "user.email=a@example.com"]
    for args in (["add", "-A"], [*identity, "commit", "-m", message]):
        subprocess.run(["git", *args], cwd=path, check=True, capture_output=True)


def make_repo(path, names):
    """Each commit adds a source file and its test."""
    path.mkdir(exist_ok=True)
    subprocess.run(["git", "init", "-b", "main"], cwd=path, check=True, capture_output=True)
    for i, name in enumerate(names):
        files = {
            f"{name}.py": f"value_{name} = {i}\n",
            f"tests/test_{name}.py": f"assert value_{name} == {i}\n",
        }
        commit(path, f"Add {name} (#{i})\n\nCo-Authored-By: Someone <s@example.com>", files)
    return path


@pytest.fixture
def repo(tmp_path):
    return make_repo(tmp_path, "abcdef")


def answer(row):
    return row["messages"][-1]["content"]


def question(row):
    return row["messages"][1]["content"]


def test_changes_are_read_oldest_first_without_trailers_or_pr_numbers(prepare, repo):
    changes = prepare.read_changes(repo, "HEAD")
    assert [c.description for c in changes] == [f"Add {n}" for n in "abcdef"]
    assert changes[0].files.keys() == {"a.py", "tests/test_a.py"}
    assert changes[0].files["a.py"] == "@@ -0,0 +1 @@\n+value_a = 0\n"


def test_each_kind_of_damage_changes_one_thing(prepare, repo):
    changes = prepare.read_changes(repo, "HEAD")
    good = changes[0]
    made = prepare.damage(good, changes, random.Random(0))
    assert made.keys() == {"swapped", "extra", "missing"}

    assert made["swapped"].files == good.files
    assert made["swapped"].description != good.description

    assert made["extra"].description == good.description
    assert len(made["extra"].files) == len(good.files) + 1
    assert made["extra"].files.items() > good.files.items()

    assert made["missing"].description == good.description
    assert made["missing"].files.keys() == {"tests/test_a.py"}


def test_a_swapped_description_prefers_work_on_the_same_files(prepare):
    def change(description, *files):
        return prepare.Change(description, description, dict.fromkeys(files, "@@\n"))

    good = change("good", "a.py")
    others = [good, change("far", "z.py"), change("near", "a.py", "b.py")]
    for seed in range(10):
        made = prepare.damage(good, others, random.Random(seed))
        assert made["swapped"].description == "near"


def test_a_change_with_no_source_or_only_source_cannot_lose_it(prepare):
    for files in ({"README.md": ""}, {"a.py": ""}):
        assert "missing" not in prepare.damage(prepare.Change("s", "d", files), [], None)


def test_one_answer_for_everything_does_not_pay(prepare, repo):
    changes = prepare.read_changes(repo, "HEAD")
    held_out = [answer(r) for r in prepare.eval_rows(changes)]
    assert held_out.count("merge") == held_out.count("review") == len(changes)
    weight = {"merge": 0, "review": 0}
    for row in prepare.train_rows(changes):
        weight[answer(row)] += row["weight"]
    assert weight["merge"] == weight["review"] > 0


def test_every_file_shows_in_a_long_change(prepare):
    files = {f"{i}.py": f"first line of {i}\n" + "x" * 50_000 for i in range(10)}
    text = prepare.render(prepare.Change("s", "d", files))
    assert len(text) < prepare.MAX_DIFF + 1000
    assert all(f"first line of {i}" in text for i in range(10))


def test_held_out_changes_never_show_in_training(prepare, repo, monkeypatch):
    out = repo / "out"
    argv = ["prepare.py", "--repo", str(repo), "--split", "HEAD~3", "--rev", "HEAD"]
    monkeypatch.setattr(sys, "argv", [*argv, "--out", str(out)])
    prepare.main()
    train, held_out = (out / "train.jsonl").read_text(), (out / "eval.jsonl").read_text()
    assert all(f"value_{n}" in train and f"value_{n}" not in held_out for n in "abc")
    assert all(f"value_{n}" in held_out and f"value_{n}" not in train for n in "def")


def test_another_repo_adds_training_rows_and_leaves_the_held_out_ones(
    prepare, repo, tmp_path_factory, monkeypatch
):
    other = make_repo(tmp_path_factory.mktemp("other"), "xyz")
    argv = ["prepare.py", "--repo", str(repo), "--split", "HEAD~3", "--rev", "HEAD"]
    written = {}
    for name, extra in {"alone": [], "both": ["--train-repo", str(other)]}.items():
        out = tmp_path_factory.mktemp(name)
        monkeypatch.setattr(sys, "argv", [*argv, *extra, "--out", str(out)])
        prepare.main()
        written[name] = [(out / f"{s}.jsonl").read_text() for s in ("train", "eval")]
    (train, held_out), (more, same) = written["alone"], written["both"]
    assert same == held_out
    assert more.startswith(train)
    added = more.removeprefix(train)
    assert all(f"value_{n}" in added for n in "xyz")
    assert not any(f"value_{n}" in added for n in "abcdef")


def test_a_held_out_repo_is_the_only_one_scored_and_is_never_trained_on(
    prepare, repo, tmp_path_factory, monkeypatch
):
    unseen = make_repo(tmp_path_factory.mktemp("unseen"), "xyz")
    out = tmp_path_factory.mktemp("out")
    argv = ["prepare.py", "--repo", str(repo), "--split", "HEAD~3", "--rev", "HEAD"]
    monkeypatch.setattr(sys, "argv", [*argv, "--eval-repo", str(unseen), "--out", str(out)])
    prepare.main()
    train, held_out = (out / "train.jsonl").read_text(), (out / "eval.jsonl").read_text()
    assert all(f"value_{n}" in held_out and f"value_{n}" not in train for n in "xyz")
    assert not any(f"value_{n}" in held_out for n in "abcdef")


def test_a_repo_cannot_be_both_trained_on_and_held_out(prepare, repo, monkeypatch):
    argv = ["prepare.py", "--repo", str(repo), "--split", "HEAD~3", "--rev", "HEAD"]
    both = ["--train-repo", str(repo), "--eval-repo", str(repo / ".")]
    monkeypatch.setattr(sys, "argv", [*argv, *both, "--out", str(repo / "out")])
    with pytest.raises(SystemExit):
        prepare.main()
    assert not (repo / "out").exists()


def test_another_repo_gives_its_newest_changes_without_bots_or_huge_ones(
    prepare, repo, monkeypatch
):
    commit(repo, "Bump a", {"a.py": "value_a = 9\n"}, author="dependabot[bot]")
    commit(repo, "Reformat", {f"many/{i}.py": "x = 1\n" for i in range(prepare.MAX_FILES + 1)})
    monkeypatch.setattr(prepare, "REPO_CHANGES", 2)
    assert [c.description for c in prepare.newest_changes(repo)] == ["Add f", "Add e"]


def test_the_rows_repeat(prepare, repo):
    changes = prepare.read_changes(repo, "HEAD")
    assert prepare.train_rows(changes) == prepare.train_rows(changes)


def test_the_config_loads_and_stays_local():
    cfg = load_config(ROOT / "configs/change-check.yaml")
    assert cfg.data_policy == "local-only" and cfg.eval.metric == "exact"
