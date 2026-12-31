import json
import sys
from unittest.mock import MagicMock

import pytest

from flywheel.backends import torch_worker
from flywheel.config import Hyperparameters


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


class FakeLoss:
    """Records the scale each row's loss carries when backward runs."""

    def __init__(self, row, pulls, scale=1.0):
        self.row, self.pulls, self.scale = row, pulls, scale

    def __mul__(self, factor):
        return FakeLoss(self.row, self.pulls, self.scale * factor)

    def __truediv__(self, divisor):
        return self * (1 / divisor)

    def backward(self):
        self.pulls[self.row] = self.pulls.get(self.row, 0.0) + self.scale

    def item(self):
        return self.scale


@pytest.fixture
def one_epoch(monkeypatch, tmp_path):
    """Run the real train() over rows with these weights, with torch, peft and
    transformers faked. Returns each row's total pull on the gradient and each
    step's clip limit."""

    def run(weights, accum):
        fakes = {
            name: MagicMock()
            for name in ("torch", "peft", "safetensors", "safetensors.torch", "transformers")
        }
        torch = fakes["torch"]
        torch.save.side_effect = lambda state, path: path.write_text("")
        torch.cuda.is_available.return_value = False
        for name, module in fakes.items():
            monkeypatch.setitem(sys.modules, name, module)
        data = {"train": [([i], 1, w) for i, w in enumerate(weights)], "valid": []}
        pulls = {}
        monkeypatch.setattr(torch_worker, "load_base", lambda spec: (MagicMock(), MagicMock()))
        monkeypatch.setattr(torch_worker, "prepare", lambda tok, path, *rest: (data[path], 0))
        monkeypatch.setattr(
            torch_worker, "answer_loss", lambda model, ids, n_answer: FakeLoss(ids[0], pulls)
        )
        out = tmp_path / f"accum-{accum}"
        out.mkdir()
        hyperparameters = Hyperparameters(grad_accum=accum).model_dump()
        torch_worker.train(
            {
                "run_dir": str(out),
                "train_file": "train",
                "valid_file": "valid",
                "hyperparameters": hyperparameters,
            }
        )
        limits = [call.args[1] for call in torch.nn.utils.clip_grad_norm_.call_args_list]
        return pulls, limits

    return run


WEIGHTS = [12.0] + [1.0] * 63


@pytest.mark.parametrize("accum", [1, 4, 16, 64])
def test_a_row_of_weight_12_counts_12_times_at_any_batch_size(one_epoch, accum):
    pulls, _ = one_epoch(WEIGHTS, accum)
    assert len(pulls) == 64
    assert [pulls[0] / pulls[i] for i in range(1, 64)] == pytest.approx([12.0] * 63)


@pytest.mark.parametrize("accum", [1, 4, 16, 64])
def test_weights_leave_the_average_step_the_size_of_an_unweighted_one(one_epoch, accum):
    pulls, limits = one_epoch(WEIGHTS, accum)
    assert sum(pulls.values()) / len(limits) == pytest.approx(1.0)
    assert sum(limits) / len(limits) == pytest.approx(1.0)


def test_gradient_clipping_does_not_cancel_a_weight(one_epoch):
    _, limits = one_epoch(WEIGHTS, 1)
    assert max(limits) / min(limits) == pytest.approx(12.0)


def test_equal_weights_train_exactly_like_no_weights(one_epoch):
    pulls, limits = one_epoch([1.0] * 64, 16)
    assert set(pulls.values()) == {1 / 16}
    assert limits == [1.0] * 4
