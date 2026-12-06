# flywheel

A config-driven continuous training pipeline, and the method for running it
the same way on every machine: collect, label, train, gate, serve, with
served traffic feeding back into collect. One config per model. Each box
trains at night and serves by day.

## Machines

| Machine | `train.backend` | Status |
|---|---|---|
| MacBook Pro, M5 Max, 128 GB | `mlx` (mlx-lm LoRA and QLoRA, `mlx_lm server`) | Backend written against mlx-lm 0.32.2; first run pending |
| Framework Desktop, Strix Halo, 128 GB | `torch` (transformers + PEFT on ROCm) | Smoke passes end to end; Insert Coin training |
| DGX Spark, GB10, 128 GB (coming) | `cuda` (the same PEFT path) | Skeleton; setup steps in `docs/backends.md` |

The pipeline, configs, registry and gate are identical everywhere; only
`train.backend` and `train.python` change per machine. Each machine keeps
its own `data/`, `runs/` and `artifacts/` (never committed).

## Use

```bash
uv sync                      # on the Mac: uv sync --extra mlx
uv run flywheel run --config configs/smoke.yaml --stage all
uv run flywheel status --config configs/smoke.yaml
uv run flywheel promote <run> --config configs/smoke.yaml --approve
uv run flywheel run --config configs/smoke.yaml --stage serve --for 50400
uv run flywheel scoreboard --config configs/smoke.yaml
```

`configs/smoke.yaml` is set for the Framework (`backend: torch`). On the Mac,
set `train.backend: mlx` and drop `train.python`.

See `CLAUDE.md` for conventions, `docs/scheduling.md` for the night-train,
day-serve schedule and `docs/backends.md` for each machine's setup.
