# Roadmap

flywheel's claim is that one box can train at night, serve by day, and get
better from its own traffic. As of 2026-12-10 the parts exist and one cycle
has run, but the claim is not yet shown:

- **The loop has not closed.** The one Insert Coin cycle was a fine-tune on
  a static file. `runs/insert-coin/traffic/` holds a single non-probe
  request, so no model has yet been trained on what it served.
- **The gate cannot see small gains.** 40 eval rows, token F1, a 0.01 margin
  and no confidence interval: a cycle-2 delta of a point or two is noise.
- **"Better" is defined by usenet, not by traffic.** The eval is a usenet
  val sample scored against human answers; traffic rows are labeled by a
  generic `qwen3:14b` teacher. Training on teacher labels can leave that
  metric flat or lower it even when users are better served.
- **A cycle does not fit in a night.** Train retrains from the base on the
  whole dataset every cycle. Cycle 1 took 16.8 h; the night window is 10 h.
- **A stranger cannot run it.** `configs/smoke.yaml` points at a personal
  venv, `configs/insert-coin.yaml` reads a private checkout, `mlx` and
  `cuda` have never run, and there is no license.

Each milestone below ends in a command or a number, and each yields one
artifact for the write-up. They are ordered so that each one makes the next
one's result readable.

## M1. A gate that can tell

Done 2026-12-10: paired bootstrap, win/tie/loss counts, side-by-side report,
`flywheel compare`. Cycle 1 holds up: +0.163, 95% interval [+0.121, +0.202].
At its spread, about 670 rows would give an interval of +/-0.01; raising the
Insert Coin sample is still open.

Make a gate result mean something before spending a night on cycle 2.

- Paired bootstrap over per-row scores: the gate reports the candidate minus
  champion delta with a 95% interval, and passes only when the interval's
  lower bound clears `gate.margin`. Per-row answers are already cached under
  `runs/<model>/gate/`, so this reruns on cycle 1 with no GPU.
- Per-row win, tie and loss counts, and the rows that got worse, in the
  gate output.
- A side-by-side report (`runs/<model>/gate/<run>.md`): question, reference,
  champion answer, candidate answer, scores. It is what the approver reads
  before `promote --approve`.
- Size the eval for the margin: report how many rows the observed variance
  needs to detect the configured margin, and raise Insert Coin's sample to
  match if an hour of gate time allows.

**Exit:** `flywheel gate` on the cycle-1 run prints a delta with an interval
and writes the side-by-side report, from cached answers.
**Write-up artifact:** "is cycle 1 actually better?" with the interval, not
a point score.

## M2. Decide what better means for traffic

A decision milestone, mostly config and a small amount of code.

- A held-out traffic slice: collect sets aside a seeded fraction of traffic
  rows as a second eval set that never enters training, the same way the
  usenet eval is kept out today.
- The gate scores both sets. Pass needs a gain on one and no significant
  loss on the other (regression guard), so traffic gains cannot quietly cost
  repair accuracy.
- Choose the traffic metric. Traffic has no reference answer from a human,
  so the candidates are: `judge` against the teacher's answer, `judge`
  pairwise (candidate vs champion, no reference), or a human-graded slice
  from the spot-check file. Pairwise judging with a local judge keeps
  `local-only` intact.

**Exit:** a config with two eval sets, a gate that reports both, and a test
that a traffic eval row cannot reach training.

Done 2026-12-10. `traffic_eval` holds out new traffic prompts, chosen from
the prompt's key, until the set is full, then freezes it; collect and train
both refuse held-out keys. The metric is a head to head: a local judge from a
different model family (gemma4:26b for Insert Coin) picks the better of the
champion's and the candidate's answers, asked in both orders. The gate
rejects a candidate whose traffic interval is entirely below zero, and skips
the set until it has `min_rows` rows. A hand-graded sample, now and then,
checks that the judge agrees with a person.
**Write-up artifact:** the definition of "better" and why.

## M3. Cycles that fit in a night

- Warm start: train from the champion's adapter on rows the champion has not
  seen, mixed with a seeded replay sample of older rows, instead of
  retraining from the base on everything. The run id already hashes the
  inputs; it would also hash the parent adapter.
- A time budget: `train.max_hours` sets `max_steps` from measured seconds
  per step, so a night run ends with a usable adapter instead of a
  checkpoint.
- Label only what is worth labeling: skip traffic the champion already
  answered well (by judge or by agreement with the teacher), so teacher time
  and train time go to the rows that can move the model.
- A full retrain from the base stays available as an explicit command, for
  when the replay mix drifts.

**Exit:** an Insert Coin cycle on a day of traffic finishes collect, label,
train and gate inside 10 hours on the Framework.

Built 2026-12-10: `train.warm_start: {replay}` starts from the champion's
adapter on rows it has not seen plus replay, refuses a changed LoRA shape,
and trains nothing when nothing is new; `train.max_hours` caps steps at the
last measured step time (159 s on Insert Coin, so 6 h is 135 steps, about
2,160 rows). Run ids from before these settings still match. Labeling only
the traffic worth labeling is deferred: teacher time is small next to train
time, and M4 traffic will show whether it matters. The exit needs real
traffic, so it is checked in M4.
**Write-up artifact:** hours per cycle, before and after.

## M4. Close the loop

The milestone the write-up is about. Needs real traffic, so it runs for
weeks rather than days.

- Put the champion in front of real use for repair questions (a client or a
  script pointed at the proxy on 127.0.0.1:8200), long enough to collect a
  few hundred non-probe requests.
- Run nightly cycles with the schedule from `docs/scheduling.md`, approving
  or declining each morning from the side-by-side report.
- `flywheel history`: one line per cycle with dataset size, new traffic
  rows, gate delta and interval on each eval set, decision and train hours.
- `flywheel rollback`: make the previous champion current again, recorded
  like an approval.

Built 2026-12-10: `flywheel history` (gate details are now stored with each
decision) and `flywheel rollback`. What remains is the weeks of real use.

**Exit:** at least three gated cycles whose new rows came from traffic, with
the result reported either way. A flat or negative result is still a
result.
**Write-up artifact:** the cycle history chart, and the scoreboard for the
same weeks.

## M5. Runs anywhere

- `mlx` on the Mac: smoke end to end, `pytest -m slow`, then a real model.
  Record seconds per step and peak memory in the README table.
- `cuda` on the Spark: the checklist in `docs/backends.md`, then smoke.
- Same config, three machines: one model trained on each with the same
  dataset and eval, gate scores compared. This tests the claim that only
  `train.backend` and `train.python` differ.
- `train.python` gets a documented default (a venv flywheel can create for
  the backend), so a fresh clone needs no hand-built environment.

**Exit:** the README machine table shows a completed smoke on all three
backends.
**Write-up artifact:** the per-machine table (s/step, peak memory, gate
score, cost).

## M6. Something a stranger can run

- A public example: a small open dataset and eval with a config that goes
  from clone to a gate result on one consumer GPU or a Mac in under an hour.
  `smoke.yaml` without the personal venv path.
- `flywheel init <name>` writes a starter config with comments.
- `flywheel doctor`: checks the backend interpreter, the GPU, ports and the
  data policy, and says what to fix.
- License, CONTRIBUTING, a CI job for the non-GPU tests on macOS, and a
  README written for someone who has never seen the repo. Insert Coin stays
  as a case study, not a required path.

**Exit:** a fresh clone on a machine that has never run flywheel reaches a
gate result by following the README alone.

Built 2026-12-10: `flywheel init`, `flywheel doctor`, `FLYWHEEL_BACKEND` and
`FLYWHEEL_PYTHON` so one committed config runs on every machine (smoke.yaml
no longer names a personal venv), a README quickstart, CONTRIBUTING, and CI
on macOS. The public example (docs/example.md, Dolly) is the dataset
larger than smoke.

Fresh-clone test, 2026-12-11: a clean clone from GitHub followed the README
quickstart (uv sync, doctor, `--stage all`, compare) to a gate result in
under a minute on the Framework. Caveat: the same box, so the ROCm torch
venv and the model cache already existed; the first run on another machine
is the real test. Licensed MIT.
**Write-up artifact:** the quickstart.

## Reinforcement learning

Planned separately, as R1 to R4, in `docs/rl-plan.md`. R1 is built: a toy
environment and `flywheel rl-check`, which needs no GPU. The first real target
is a small change checker trained on the history of public repositories
(`configs/change-check.yaml`), tested on one it never trains on.

## Found along the way (2026-12-10)

- Thinking models (qwen3, gemma4) spend a short max_tokens thinking and
  answer nothing through ollama's OpenAI endpoint. Teacher and judge take
  `reasoning_effort: none`; a judge reply with no verdict is an error.
- ollama 0.35's Vulkan runner on the Framework crashed loading gemma4 and
  phi4 models while Qwen models loaded fine, so the example's traffic judge
  is qwen3:14b, a different size from its qwen3:8b teacher but the same
  family. The Insert Coin judge (gemma4:26b) has to load before its traffic
  set reaches 30 rows.
- ollama's OpenAI endpoint ignores the Modelfile's temperature and top_p: a
  request without them is sampled at 1.0 and 1.0, so Insert Coin's shadow
  answers were not sampled at the configured 0.6 and 0.95.
  `serve.ollama.fill_sampling` (2026-12-23, off by default) has the proxy add
  them. Turn it on before comparing served answers with anything.
- The public example ran end to end; both fine-tunes were worse than the
  base and were rejected (docs/example.md).

## Open decisions

- **Visibility.** The repo is licensed MIT and still private.
- **Feedback capture.** A thumbs or correction endpoint on the proxy would
  give traffic a human signal, which is better than a teacher label. It adds
  surface to the proxy; it is an architecture change and needs a yes first.
- **Morning notification.** A push or email when a gate passes would make
  the schedule unattended. It is a new network call, so it needs a
  `data_policy` check and a test, and it is also an architecture question.
- **vLLM serving.** Worth it only if day traffic outgrows the builtin
  server, which M4 will show.
- **Order of M5 and M4.** M4 needs weeks of wall time with little work, so
  M5 can run in parallel on the other machines while traffic accumulates.
