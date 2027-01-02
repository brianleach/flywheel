# CLAUDE.md

flywheel is a config-driven continuous training pipeline. One loop, one
config per model:

```
collect -> label -> train -> gate -> serve
   ^                                   |
   +------- served traffic logs -------+
```

The goal is a box that trains at night and serves by day. flywheel is the
one method used on every machine, so the code stays hardware-agnostic:

- MacBook Pro, M5 Max: `mlx` backend.
- Framework Desktop, Strix Halo (ROCm): `torch` backend.
- DGX Spark (aarch64, CUDA 13), coming: `cuda` backend, the same PEFT path.

Only `train.backend` and `train.python` differ per machine. Anything
machine-specific belongs in a backend or in docs/backends.md, never in a
stage.

AGENTS.md is a symlink to this file. Edit this file only.

## Commands

```bash
uv sync                                   # install (add --extra mlx on a Mac)
uv run ruff check . && uv run ruff format --check .
uv run pytest                             # unit tests; GPU tests are marked slow
uv run pytest -m slow                     # GPU tests on a machine with a backend
uv run flywheel run --config configs/smoke.yaml --stage all
```

## Layout

- `configs/<model>.yaml`: everything about one model. Loaded into Pydantic
  models in `src/flywheel/config.py`.
- `src/flywheel/stages/`: one module per stage. Each stage is idempotent and
  resumable: it reads its inputs from the registry, skips work whose output
  already exists, and records what it did.
- `src/flywheel/tasks/`: task types (`lora-llm` today). Stages call only the
  `Task` interface, so a new task type is a new module, not a stage change.
- `src/flywheel/backends/`: trainer and server backends (`mlx`, `torch`).
- `src/flywheel/envs/`, `src/flywheel/rl.py`: environments for RL and the
  reward check. `envs/` imports only the standard library. The stages do not
  run RL yet; `docs/rl-plan.md` has the plan.
- `src/flywheel/rl_signal.py`: samples a model on training rows to see whether
  RL has anything to learn from.
- `src/flywheel/registry.py`: the SQLite run registry and scoreboard.
- `src/flywheel/policy.py`: the `data_policy` checks.

## Rules

- **This repo is public. Sanitize before committing.** No private project
  names, personal paths, customer data, or secrets in code, docs, tests,
  examples, configs, or commit messages. Use generic placeholders such as
  `~/code/other/configs/model.yaml` or `configs/a.yaml`. Model configs, data,
  runs and artifacts may live in separate repos that are private; keep their
  names, paths and contents out of this repo.
- **Never commit data, model weights, adapters or secrets.** `data/`,
  `artifacts/`, `runs/` and `.env` are ignored.
- **Secrets come from environment variables only.** A config names the
  variable (`api_key_env: OPENAI_API_KEY`), never the value.
- **`data_policy: local-only` is enforced in code, not only in config
  validation.** Every remote call site (labeler, judge, log sink) checks it
  when it is constructed. This code will be deployed separately for
  regulated data: a change that adds a network call must add a policy check
  and a test that fails without it.
- **The held-out eval set never enters training.** Collect drops eval rows,
  and train refuses a dataset that overlaps the eval set.
- **Promotion needs a passing gate and a human.** `flywheel promote <run>
  --approve`. Every gate result and every approval is recorded.
- **Model servers bind to 127.0.0.1 only.**
- **Every stage has unit tests.** Tests must not need a GPU, a model
  download or the network; mark those `slow`.
- Keep it small: one read-only jobs page is allowed (no actions, no
  framework), no queue, no database server. It binds to 127.0.0.1, and a
  public name for it needs its login. Prefer boring code over frameworks. Ask
  before a change to the architecture.
- Python 3.12, uv, Typer, Pydantic, pytest, ruff.
- Check current docs for mlx-lm, PEFT and vLLM before using their CLI or API;
  they change often.

## Commits

- Plain messages, no conventional-commit prefixes.
- No em dashes anywhere: code, docs, commit messages.
- Run ruff and pytest before every commit and push. Commit and push at each
  milestone with tests passing.

## Training on the Framework Desktop (ROCm, gfx1151)

Lessons from earlier projects on this box; follow them for any real run:

- Train on `powerprofilesctl set balanced`; `performance` has hung the box.
- No ollama model loaded and no llama.cpp Vulkan server running during a
  ROCm training run.
- bf16, eager attention, gradient checkpointing, and
  `PYTORCH_ALLOC_CONF=expandable_segments:True`.
- Save checkpoints often; a hard hang needs a power cycle and can lose the
  current step.
