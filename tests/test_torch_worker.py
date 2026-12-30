import json

import pytest

from flywheel.backends import torch_worker


class FakeTokenizer:
    eos_token = "<eos>"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        return "".join(f"{m['role']}:{m['content']}|" for m in messages)

    def __call__(self, text, add_special_tokens=False):
        return type("Encoded", (), {"input_ids": [1] * max(1, len(text))})()


def write_rows(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")


def test_prepare_reads_positive_sample_weights(tmp_path):
    path = tmp_path / "train.jsonl"
    write_rows(
        path,
        [
            {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]},
            {
                "messages": [
                    {"role": "user", "content": "c"},
                    {"role": "assistant", "content": "d"},
                ],
                "weight": 3.5,
            },
        ],
    )
    examples, skipped = torch_worker.prepare(FakeTokenizer(), str(path), 1000, {})
    assert skipped == 0
    assert [weight for _, _, weight in examples] == [1.0, 3.5]


def test_prepare_rejects_non_positive_weights(tmp_path):
    path = tmp_path / "train.jsonl"
    write_rows(
        path,
        [
            {
                "messages": [
                    {"role": "user", "content": "a"},
                    {"role": "assistant", "content": "b"},
                ],
                "weight": 0,
            },
        ],
    )
    with pytest.raises(ValueError, match="weight must be positive"):
        torch_worker.prepare(FakeTokenizer(), str(path), 1000, {})
