# flywheel

A config-driven continuous training pipeline: collect, label, train, gate,
serve, with served traffic feeding back into collect. One config per model.
Trains at night, serves by day.

```bash
uv sync
uv run flywheel run --config configs/smoke.yaml --stage all
```

Then `flywheel promote <run> --config <file> --approve` to make a gated run
the champion, and `flywheel scoreboard --config <file>` to see what the box
earned this month. See `CLAUDE.md` for conventions, `docs/scheduling.md` for
the night-train, day-serve schedule and `docs/backends.md` for hardware.
