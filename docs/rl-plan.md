# Plan: reinforcement learning

Written 2027-01-01, and rewritten the same day to start from a useful task
instead of games. Status: R1 is built, and so are the data and the signal
check for R2. No model has been trained with RL here yet, and there is no RL
trainer.

## What RL adds

Today flywheel learns from answers: a row is a question with a good answer,
and training makes the model more likely to write it. RL learns from results.
The model answers the same question several times, each answer is scored, and
training makes the better ones more likely. Nobody has to write the right
answer down, only to score it.

The method is GRPO. Each question gets a group of answers (8, say), and each
answer is pushed up or down by how its score compares with its group's
average. **A group whose answers all score the same teaches nothing.** An
earlier RL pilot ended with zero optimizer steps for exactly that reason, so
much of this plan is about catching it before and during a run.

**Stays the same:** one config per model, the five stages, LoRA adapters, the
registry, the gate, human approval, `local-only`, and the rule that held-out
data never trains. Supervised configs and their run ids do not change.

## The first target: a small change checker

Does a change do what its description says, and nothing else? The model
answers `merge`, or `review` when a person should look.

`examples/change-check/prepare.py` builds the data from the history of public
repositories. The outcomes alone cannot teach it: of the first 28 pull requests
decided here, 26 were merged and the other 2 were dependency bumps replaced by
newer ones. So the script damages merged changes in ways that are known to be
wrong:

| Damage | What the model should notice |
|---|---|
| swapped | The description belongs to another change |
| extra | One file comes from an unrelated change |
| missing | The source files are gone; only tests or docs are left |

**Training rows: 2,839.** This repository's older commits, and the newest 150
changes of uv, peft, datasette, pytest and trl, without bots or changes to more
than 30 files. Damage only borrows from the same repository.

**Held-out rows: 300**, all from tox, which is never trained on, so a good score
cannot come from knowing the repository. Half are good, so giving one answer to
everything scores 0.5. Shortcuts, with the best cutoff picked on the training
rows, score more:

| Shortcut | Held-out score |
|---|---|
| Number of files | 0.51 |
| Words shared by description and diff | 0.60 |
| Whether any source file is there | 0.66 |

**A model has to beat 0.66, not only its base, to show that it reads the
change.** The last shortcut finds the missing kind without reading anything, so
read the score for each kind too.

**Result, 2027-01-02.** One supervised pass on Qwen3-0.6B, 338 steps in 71
minutes on the Framework Desktop, peak 6.4 GiB. It scored 0.773 against 0.500
for the base, delta +0.273 with a 95% interval of [+0.210, +0.340], and passed
the gate. It has not been promoted.

| Kind | Base | Source file shortcut | Shortcuts combined | Trained |
|---|---|---|---|---|
| good | 150 of 150 | 142 | 115 | 129 |
| swapped | 0 of 50 | 5 | 41 | 38 |
| extra | 0 of 50 | 2 | 14 | 31 |
| missing | 0 of 50 | 50 | 37 | 34 |
| **Score** | 0.500 | 0.663 | 0.690 | **0.773** |

"Shortcuts combined" is a logistic regression on the three shortcuts above and
the lengths of the description and the diff, fitted on the training rows. The
model beats it by 0.083, with a 95% interval of [+0.020, +0.150]: a modest gain,
mostly on the extra kind. It still calls 47 of the 150 damaged changes `merge`.

An earlier run on this repository alone, 181 training and 50 held-out rows,
scored 0.54 against 0.50 for the base and was rejected. That led to the larger
set.

The script works on any local clones and makes no network call; `fetch.sh`
downloads the public ones at pinned commits.

**What this does not show.** Made-up damage is cleaner than real mistakes. A
good score means the model can compare a description with a diff, not that it
can be trusted to merge. A real use needs a held-out set of real rejections.

## Design choices

### Single answers before episodes

A single answer per question fits what is already here. The rows are ordinary
`lora-llm` rows, collect and label run on them unchanged, and the gate scores
one answer per row, which is all it can do today. Multi-turn environments need
a gate that plays episodes, which is a change to the architecture. They wait
until a task needs them (R4).

### A training method, not a new task type

`train.method: grpo` on `lora-llm`. The same rows can then be trained either
way and compared on the same gate, which is the question worth asking. The
run id hashes every field of `train`, so the new one is added only when it is
set, as `warm_start` is. A test pins a supervised id.

### The reward is the gate's own metric

Training on one score and gating on another invites a model that is good at
the wrong thing. Two cautions:

- **Look at what a constant answer earns.** If always giving the cautious
  answer beats the base model, RL will find that first. Balance the rows, and
  report the constant answers beside every result.
- **Unequal costs.** TRL scales rewards by their spread within each group by
  default. With two possible scores in a group, that hides how far apart they
  are, so a costly mistake and a cheap one weigh about the same. Set
  `scale_rewards: none` when costs differ.

### TRL, not our own trainer

| Option | For | Against |
|---|---|---|
| Our own GRPO loop in the torch worker | No new dependency; full control | We would own the loss, token masking, batching and resume, and a wrong sign or mask looks like "RL does not work" |
| **TRL's `GRPOTrainer` (pick)** | Maintained and widely used; a single-answer task needs only a reward function; logs the share of groups with no signal | Changes often; brings `datasets`, `pandas` and `pyarrow` |

Checked against the source of TRL 1.21.0 (2026-12-29), not by running it. It
accepts transformers 4.56.2 and later except 5.25.0, and resolves with this
repo's `torch` extra. Pin the exact version in an `rl` extra and give it its
own venv, so the supervised one keeps working.

### `local-only`

Building a TRL trainer sends Hugging Face a usage ping with the trainer name,
model type and GPU name. It holds no training data, but `local-only` means
nothing leaves. The worker must set `HF_HUB_DISABLE_TELEMETRY=1` before it
imports TRL, with a test.

### Resume, warm start and limits

- **Resume:** from TRL's own checkpoints, with the step count fixed at the
  start, as now.
- **Warm start and `max_rejections`:** keep their meaning.
- **`max_hours`:** the supervised cap needs a step time from an earlier run, so
  a first RL run would have no limit. The worker should watch the clock, save
  and finish. That needs a constant learning rate, because a schedule assumes
  a known last step.

## Catching a run that learns nothing

1. **Before training:** `flywheel rl-signal` asks the model a sample of training
   rows several times each and scores the answers with the gate's metric. It
   reports the share of rows whose answers all score the same, and for each kind
   of row, how often no answer was right. It fails when too many rows are flat,
   or when a kind is never right: if the model never says `review` on a swapped
   description, RL has nothing to reinforce there. **Passing is needed, not
   enough.** A model that answers at random also gives a spread.
2. **During training:** TRL does not skip groups with no signal. It gives them
   zero weight and counts the step anyway, so a run can look finished and have
   learned nothing. It logs the share as `frac_reward_zero_std`. The worker
   reports it every step and stops with an error when it stays too high.

## Milestones

### R1. A reward check

Built 2027-01-01: a toy grid game, the `rl` config section and
`flywheel rl-check`, with no GPU. On 200 seeds a random player averages 0.114
and a scripted one 1.000, and 3.5% of groups have no signal. The game stays as
a quick test of the RL code. It is not a target.

### R2. The change checker, supervised, and its signal check

- The data and `configs/change-check.yaml`. Built 2027-01-01; collect and label
  run on it.
- The base model's score, then one supervised run as the thing RL has to beat.
  Done 2027-01-02: 0.773 against 0.500, in the section on the first target.
- Still open: `rl-signal` on the larger set. It has run only on the earlier one.
- `flywheel rl-signal`. Built 2027-01-01 and run that day on the 0.6B and 4B
  base models, with the earlier and smaller set. Both fail it with and without `--reason`: they call nearly
  every change `merge`, so RL has little to start from. `--reason` asks for a
  short reason first and scores the answer on the last line, which is how R3
  would train. The server keeps the model's own `top_k` and `top_p`,
  where TRL defaults to neither, so the spread in training may be a little wider.

The config names no Python, so `FLYWHEEL_PYTHON` must point to one that has
torch, transformers and peft. `flywheel doctor` checks it.

```bash
export FLYWHEEL_PYTHON=~/venvs/torch/bin/python
uv run flywheel doctor -c configs/change-check.yaml
examples/change-check/fetch.sh
R=data-in/change-check/repos
uv run python examples/change-check/prepare.py --eval-repo $R/tox \
  --train-repo $R/uv --train-repo $R/peft --train-repo $R/datasette \
  --train-repo $R/pytest --train-repo $R/trl
uv run flywheel run -c configs/change-check.yaml --stage collect
uv run flywheel run -c configs/change-check.yaml --stage label
uv run flywheel rl-signal -c configs/change-check.yaml --by kind
uv run flywheel rl-signal -c configs/change-check.yaml --by kind --reason
```

**Exit:** a gate line for the supervised run on the 300 held-out rows, beside
the shortcuts, and the share of groups with no signal.

### R3. GRPO on the same rows

Only if R2 shows signal. `train.method: grpo`, the TRL worker, and one run on
the GPU. The model gives a short reason before its one-word verdict: with a
known one-word answer and no reasoning, RL has little to offer over
supervised training.

**Exit:** a gate line for RL against the supervised model on the same rows.

### R4. Environments with several turns

Only when a useful task needs one, such as an agent that uses tools. It brings
a gate that plays episodes, and an adapter for OpenEnv servers on 127.0.0.1. A
remote environment is refused under `local-only`, which is already enforced.

## What would show it worked

RL beats the supervised model on held-out rows, and the low end of the 95%
interval clears `gate.margin`. Beside it, always: the base model and the
constant answers. A rising training reward alone is not evidence. A flat or
negative result is reported the same way.

## Risks

- **No signal.** See above.
- **Shortcuts.** The model may learn what made-up damage looks like. Read the
  gate report, and check it on real rejected changes before any real use.
- **Small data.** About 800 changes is still little. More repositories are the
  fix.
- **Speed on ROCm is unknown.** Most of an RL step is generating text. Record
  the seconds per step before planning anything larger.
- **TRL churn.** Hence the exact pin.
- **The `mlx` backend has no GRPO path.** RL is `torch` and `cuda` only.
