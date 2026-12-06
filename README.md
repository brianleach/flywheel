# flywheel

A config-driven continuous training pipeline: collect, label, train, gate,
serve, with served traffic feeding back into collect. One config per model.
Trains at night, serves by day.

```bash
uv sync
uv run flywheel run --config configs/smoke.yaml --stage all
```

See `CLAUDE.md` for conventions and `docs/` for backends and scheduling.
