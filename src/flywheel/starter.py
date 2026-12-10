"""The config `flywheel init` writes."""

from pathlib import Path

STARTER = """# {name}: written by flywheel init. Every setting is in src/flywheel/config.py.
name: {name}
task: lora-llm
# local-only: every teacher, judge and log sink must be on 127.0.0.1.
data_policy: local-only
base_model: {base_model}
sources:
  # JSONL rows of {{"messages": [...]}}; a row ending in an assistant turn is labeled.
  - type: file
    path: data-in/{name}/train.jsonl
  # What the served model answered, logged by the serve stage.
  - type: traffic
labeler:
  rules:
    min_answer_chars: 0
  # An OpenAI-compatible model that answers unlabeled rows, e.g. ollama:
  # teacher:
  #   base_url: http://127.0.0.1:11434/v1
  #   model: qwen3:14b
  #   unload_ollama: true
train:
  # torch (ROCm), cuda (NVIDIA) or mlx (Apple silicon). FLYWHEEL_BACKEND and
  # FLYWHEEL_PYTHON override these two per machine.
  backend: {backend}
  # python: ~/venvs/torch/bin/python
  hyperparameters:
    rank: 16
    alpha: 32
    epochs: 1
    batch_size: 1
    grad_accum: 8
    max_seq_len: 2048
  # Once a champion exists, train from it on new rows plus replay:
  # warm_start:
  #   replay: 1.0
  # max_hours: 6
eval:
  # Held out: never enters training. Rows need a reference answer for token_f1.
  path: data-in/{name}/eval.jsonl
  metric: token_f1
  max_tokens: 512
# Hold out a slice of served traffic and judge it head to head:
# traffic_eval:
#   fraction: 0.2
#   size: 100
#   judge:
#     base_url: http://127.0.0.1:11434/v1
#     model: gemma4:26b
gate:
  margin: 0.01
serve:
  port: 8300
"""


def write_starter(configs: Path, name: str, backend: str, base_model: str) -> Path:
    path = configs / f"{name}.yaml"
    if path.exists():
        raise FileExistsError(f"{path} exists; pick another name")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(STARTER.format(name=name, backend=backend, base_model=base_model))
    return path
