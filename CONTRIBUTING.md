# Contributing

flywheel stays small: one loop, one config per model, SQLite for state, no
queue, no database server. One local, read-only jobs page is allowed: no
actions, no framework. Open an issue before a change to that shape.

## Setup

```bash
uv sync
uv run ruff check . && uv run ruff format --check .
uv run pytest            # no GPU, no model download, no network
uv run pytest -m slow    # on a machine with a backend
```

## Rules a change has to keep

- `data_policy: local-only` is enforced in code. A change that adds a
  network call checks the policy where the client is built, with a test that
  fails without the check.
- The held-out eval sets never enter training: collect drops them and train
  refuses them.
- Promotion needs a passing gate and a human.
- Model servers bind to 127.0.0.1.
- Every stage has unit tests that need no GPU; GPU tests are marked `slow`.
- Machine-specific code lives in a backend, never in a stage.

Plain commit messages, no conventional-commit prefixes.
