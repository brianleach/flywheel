# flywheel

flywheel keeps retraining a small model on the questions people actually
ask it, on your own machine, so the model gets better from its own use.

```
users ask questions -> the model answers (by day)
        ^                                   |
  best model is served          questions are logged
        ^                                   v
 a human approves the swap  <-  overnight: label, retrain, test
```

- **By day** the box serves the current best model (the champion) and logs
  every request.
- **By night** it labels the new questions with a bigger local model,
  trains a candidate from the champion, and tests the candidate against the
  champion on questions neither trained on.
- **In the morning** a human reads a side-by-side report and approves the
  swap, or it is rejected and nothing changes.

The question it is built to answer: can a box you own, training at night
and serving by day, make a model measurably better from its own traffic,
with the data never leaving the machine? One config per model, and the same
config runs on a Mac (mlx), an AMD box (ROCm) and an NVIDIA box (CUDA).

The test case is Insert Coin, a pinball and arcade repair assistant. Its
first cycle beat the base Qwen3-8B clearly (token F1 +0.16 on 100 held-out
repair threads, 91 better, 9 worse). The live site now copies every chat
to the box in shadow mode, so the next cycles train on real use.
`docs/roadmap.md` has the plan and `docs/serving-insert-coin.md` how the
model serves the real site.

## Quickstart

On any machine with a GPU backend (an NVIDIA or ROCm GPU with torch, or
Apple silicon with mlx):

```bash
git clone https://github.com/brianleach/flywheel && cd flywheel
uv sync --extra torch            # Apple silicon: uv sync --extra mlx
# Where torch lives in its own venv (ROCm, CUDA builds), point at it:
export FLYWHEEL_PYTHON=~/venvs/torch/bin/python
# On a Mac: export FLYWHEEL_BACKEND=mlx
uv run flywheel doctor -c configs/smoke.yaml
uv run flywheel run -c configs/smoke.yaml --stage all
uv run flywheel compare <run> -c configs/smoke.yaml
```

The smoke config fine-tunes a 135M model on a few rows in under a minute and
gates it against the base. `docs/example.md` runs the whole loop, traffic
included, on open data. For your own model: `flywheel init <name>` writes a
commented starter config.

## How a cycle is judged

- **Usenet-style eval:** a fixed held-out file, scored per row; the gate
  passes when the low end of a paired 95% bootstrap interval on the
  difference clears the margin.
- **Traffic eval:** a held-out slice of served traffic, judged head to head
  in both orders by a local model of a different family; a significant loss
  rejects the candidate.
- **A human approves** after reading the side-by-side report.

`eval.metric` scores each eval row: `token_f1`, `exact` and `contains`
against the reference answer, `judge` by a local model, or `command` by
running a tool. With `metric: command`, `eval.command` is an argv list run
without a shell, from the config's root, once per row; eval rows need no
reference answer. It gets
`{"key": ..., "row": ..., "answer": ...}` as JSON on stdin and prints its
score, a number from 0 to 1, as the last non-empty line of stdout. Scores are
cached per row under a hash of the command, so a stopped gate resumes and a
changed command rescores (editing a script the command names does not
change the hash, so rename it or add an argument). A non-zero exit, a timeout
(`eval.command_timeout_s`, default 1800) or a last line that is not a score
stops the gate with the row's key and the end of stderr, rather than scoring
the row as zero. The command runs after the model server has stopped, so it
has the machine to itself.

See `docs/roadmap.md` for where the project is going, and `docs/rl-plan.md`
for training from rewards instead of answers, which has only just started.

## Serving a live site

`flywheel run --stage serve` puts the champion behind a logging proxy on
127.0.0.1. Three settings take it from a local endpoint to one a hosted app
can use:

- **`serve.engine: ollama`** converts the champion to a quantized GGUF and
  serves it through the local ollama, which streams and is much faster
  than the builtin transformers server. `serve.ollama.template` fixes the
  chat format when it differs from the model's own (Qwen3 with thinking
  off, for one).
- **`serve.api_key_env`** makes the proxy refuse requests without that
  variable's value as a bearer token.
- **Shadow requests:** a request with `X-Flywheel-Shadow: 1` is answered
  202 at once and generated and logged afterwards. The app keeps answering
  with its current model and copies each turn to the box, which logs its
  own answer for training and comparison, without the app ever waiting.

The server stays bound to 127.0.0.1; a Cloudflare tunnel (or similar)
carries the app's requests to it. `docs/serving-insert-coin.md` is the
worked case: tunnel, key, the app-side call and the privacy wording.
`docs/scheduling.md` runs serving as a boot service that the night job
pauses for training.

## Machines

| Machine | `train.backend` | Status |
|---|---|---|
| MacBook Pro, M5 Max, 128 GB | `mlx` (mlx-lm LoRA and QLoRA, `mlx_lm server`) | Backend written against mlx-lm 0.32.2; first run pending |
| Framework Desktop, Strix Halo, 128 GB | `torch` (transformers + PEFT on ROCm) | Smoke passes end to end; Insert Coin cycle done 2026-12-07 |
| DGX Spark, GB10, 128 GB (coming) | `cuda` (the same PEFT path) | Skeleton; setup steps in `docs/backends.md` |

The pipeline, configs, registry and gate are identical everywhere; only
`train.backend` and `train.python` change per machine. Each machine keeps
its own `data/`, `runs/` and `artifacts/` (never committed).

## Runs so far

| Date | Machine | Model | Result |
|---|---|---|---|
| 2026-12-05 | Framework | `configs/smoke.yaml`, SmolLM2-135M | `--stage all` from clean in 18 s; gate 0.875 vs base 0.3525 |
| 2026-12-07 | Framework | `configs/insert-coin.yaml`, Qwen3-8B LoRA r16 | First real cycle. Train: 3,040 rows, 380 steps, 159 s a step (16.8 h), peak 25.5 GiB, train loss 0.68, valid loss 0.82. Gate: token F1 0.5965 vs base 0.4336 on 40 held-out rows, approved, `insert-coin-268ecb7108` is champion. Served through the logging proxy; traffic logged; scoreboard 18.2 train hours. Rechecked 2026-12-10 with the paired gate: delta +0.163, 95% interval [+0.121, +0.202], 38 of 40 rows better. On 100 rows, 2026-12-11: 0.5967 vs 0.4372, delta +0.159, 95% interval [+0.135, +0.183], 91 better, 9 worse |

## Picking up after a restart

State lives on disk (`runs/flywheel.db`, `runs/<model>/`, `artifacts/<model>/`), so a reboot loses nothing. On the Framework:

1. `powerprofilesctl get` says `balanced`. During training no ollama model is loaded (`curl -s 127.0.0.1:11434/api/ps`); the night job stops serving first.
2. `uv run flywheel status -c configs/insert-coin.yaml` shows the champion and any pending gate.
3. A train stage that was interrupted resumes from its last checkpoint when the same command runs again.

Next for Insert Coin:

- Serving runs as the `flywheel-serve` user service (127.0.0.1:8200, started at boot). Traffic goes to `runs/insert-coin/traffic/`.
- The next cycle: `uv run flywheel run -c configs/insert-coin.yaml --stage all`. It collects new traffic, labels it, trains only if the dataset changed, gates against the champion and waits for approval.
- The `flywheel-night` timer runs the cycle at 22:00, pausing serving while it trains; `docs/scheduling.md` has the units.
- The model is trained on arcade and pinball repair threads; check it by hand with a repair question, not a general one.

Next for flywheel: the first `mlx` run on the Mac (smoke, then `uv run pytest -m slow`), then the Spark checklist in `docs/backends.md`.

## Use

```bash
uv sync                      # on the Mac: uv sync --extra mlx
uv run flywheel run --config configs/smoke.yaml --stage all
uv run flywheel status --config configs/smoke.yaml
uv run flywheel compare <run> --config configs/smoke.yaml   # side-by-side report, no decision
uv run flywheel promote <run> --config configs/smoke.yaml --approve
uv run flywheel history --config configs/smoke.yaml      # one line per cycle
uv run flywheel rollback --config configs/smoke.yaml     # previous champion back
uv run flywheel run --config configs/smoke.yaml --stage serve --for 50400
uv run flywheel scoreboard --config configs/smoke.yaml
uv run flywheel ui --config configs/smoke.yaml           # jobs page at http://127.0.0.1:8700/
```

`flywheel ui` shows, for each `-c` config, what is running and how far along
it is, past runs, gate results, anything waiting for approval, and how much
real use has been logged. It binds to 127.0.0.1, only reads, and shows counts,
names, scores and times, never a prompt or an answer. `--timer <name>` adds
the next start of a systemd user timer. `--public-host` and `--token-env` put
it behind a login for use with a tunnel (`docs/scheduling.md`).

To run a config that lives in another repo, or from a systemd unit with no
`WorkingDirectory`, install the command once with
`uv tool install --editable ~/code/flywheel`; see `docs/scheduling.md`.

`configs/smoke.yaml` is set for the Framework (`backend: torch`). On the Mac,
set `train.backend: mlx` and drop `train.python`.

See `CLAUDE.md` for conventions, `docs/scheduling.md` for the night-train,
day-serve schedule and `docs/backends.md` for each machine's setup.

## License

MIT. See `LICENSE`.
