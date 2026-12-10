# The public example: one full turn of the loop

A reproducible run of every stage, traffic included, on open data and a
small model. It needs one GPU backend and ollama with `qwen3:8b` (the
teacher) and `gemma4:e4b` (the traffic judge).

The data is the `closed_qa` part of databricks-dolly-15k (CC BY-SA 3.0): a
passage, a question about it, and a short human answer. It is downloaded,
never committed.

## 1. Data

```bash
uv run python examples/dolly/prepare.py
```

600 labeled rows to start from, 100 held-out eval rows, and about 1,070
unlabeled questions that stand in for users.

## 2. The first cycle

```bash
uv run flywheel doctor -c configs/example.yaml
uv run flywheel run -c configs/example.yaml --stage all
uv run flywheel compare <run> -c configs/example.yaml   # read the report
uv run flywheel promote <run> -c configs/example.yaml --approve
```

Collect versions the data, label has nothing to label, train fine-tunes
Qwen3-0.6B from the base, and the gate scores it against the base on the
eval set.

## 3. A day of traffic

```bash
uv run flywheel run -c configs/example.yaml --stage serve --for 3600 &
uv run flywheel replay data-in/example/questions.jsonl -c configs/example.yaml --count 200
uv run flywheel stop -c configs/example.yaml
```

The champion answers 200 questions through the logging proxy, the way an
application would call it.

## 4. The second cycle

```bash
uv run flywheel run -c configs/example.yaml --stage all
uv run flywheel history -c configs/example.yaml
```

Collect holds out a fifth of the new questions as the traffic eval set and
keeps the rest; the teacher answers those; train starts from the champion
on the new rows plus as many replayed ones; the gate scores the candidate
on the eval file and judges it head to head against the champion on the
held-out traffic.
