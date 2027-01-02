"""The per-model config, loaded from configs/<model>.yaml."""

import os
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from flywheel.policy import DataPolicy, PolicyViolation, is_loopback_url


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FileSource(Strict):
    type: Literal["file"]
    path: Path
    """A .jsonl file, or a directory whose *.jsonl files are imported."""


class TrafficSource(Strict):
    type: Literal["traffic"]
    """Request logs written by this model's serve stage."""


Source = Annotated[FileSource | TrafficSource, Field(discriminator="type")]


class Rule(Strict):
    match: str
    """Regex on the last user message."""
    response: str


class RulesLabeler(Strict):
    drop_if: list[str] = []
    """Regexes on the last user message; a matching row is dropped."""
    min_answer_chars: int = 0
    responses: list[Rule] = []
    """Fixed answers for unlabeled rows whose prompt matches."""


class TeacherLabeler(Strict):
    base_url: str
    """OpenAI-compatible base URL, e.g. http://127.0.0.1:11434/v1"""
    model: str
    api_key_env: str | None = None
    """Name of the environment variable holding the key. Never the key."""
    max_tokens: int = 1024
    temperature: float = 0.0
    timeout_s: float = 300.0
    limit: int | None = None
    """Label at most this many rows per run (the rest wait for the next run)."""
    reasoning_effort: str | None = None
    """Sent as-is. "none" turns thinking off on ollama, where a thinking
    model otherwise spends max_tokens thinking and answers nothing."""
    unload_ollama: bool = False
    """After labeling, ask ollama (at this base_url's host) to unload the
    model, so the train preflight finds the GPU free."""


class SpotCheck(Strict):
    sample: int = 20
    seed: int = 0


class Labeler(Strict):
    rules: RulesLabeler = RulesLabeler()
    teacher: TeacherLabeler | None = None
    spot_check: SpotCheck = SpotCheck()


class Hyperparameters(Strict):
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: list[str] = ["q_proj", "k_proj", "v_proj", "o_proj"]
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.03
    epochs: float = 1.0
    max_steps: int | None = None
    """Overrides epochs when set."""
    batch_size: int = 1
    grad_accum: int = 1
    max_seq_len: int = 2048
    """Rows longer than this are skipped, not truncated: truncation cuts answers."""
    save_steps: int = 10
    valid_fraction: float = 0.05
    seed: int = 0
    num_layers: int = 16
    """mlx only: how many layers get adapters."""


class WarmStart(Strict):
    replay: float = Field(1.0, ge=0)
    """Earlier rows replayed per new row, so the new rows do not wash out
    what the champion already knew."""
    min_new_rows: int = Field(1, ge=1)
    """Train waits for this many rows the champion has not seen, and for this
    many again after each finished run from the same champion with the same
    recipe: a handful rarely moves the gate, and every gate costs hours of eval."""


class Train(Strict):
    backend: Literal["mlx", "torch", "cuda"]
    method: Literal["lora", "qlora"] = "lora"
    python: Path | None = None
    """Interpreter for the backend worker, e.g. a ROCm torch venv. Default: this one."""
    env: dict[str, str] = {}
    hyperparameters: Hyperparameters = Hyperparameters()
    preflight: bool = True
    """torch: refuse to train beside a running model server or loaded ollama model."""
    warm_start: WarmStart | None = None
    """Train from the champion's adapter on rows it has not seen, plus replay,
    instead of from the base on everything. Unset for a full retrain."""
    max_hours: float | None = Field(None, gt=0)
    """Cap steps so training ends within this many hours, at the step time
    measured on this model's last run with the same backend."""
    attention_chunk: int | None = Field(None, gt=0)
    """torch: compute attention this many query rows at a time, so rows of
    10k tokens and more fit in GPU memory. Same math, a little slower."""


class Judge(Strict):
    base_url: str
    model: str
    api_key_env: str | None = None
    timeout_s: float = 300.0
    unload_ollama: bool = False
    """Unload the judge from ollama when judging ends, so the GPU is free."""
    reasoning_effort: str | None = None
    """Sent as-is; "none" turns thinking off on ollama. A judge replies in a
    few tokens, so a thinking judge needs it."""


class Eval(Strict):
    path: Path
    """Held-out JSONL. Never enters training."""
    limit: int | None = None
    """Use the first N rows (fixed, so the set never moves)."""
    sample: int | None = None
    """Use a seeded random sample of N rows instead; fixed for a given seed."""
    seed: int = 0
    metric: Literal["token_f1", "exact", "contains", "judge", "command"] = "token_f1"
    judge: Judge | None = None
    command: list[str] | None = None
    """metric command: argv run without a shell, from the config's root, once
    per row; see gate.command_scores."""
    command_timeout_s: float = 1800.0
    max_tokens: int = 512
    timeout_s: float = 900.0
    """Seconds one answer may take; a long answer from an 8B model on the
    Framework passed 5 minutes."""

    @model_validator(mode="after")
    def _judge_needs_endpoint(self):
        if self.metric == "judge" and self.judge is None:
            raise ValueError("eval.metric judge needs eval.judge")
        if self.metric == "command" and not self.command:
            raise ValueError("eval.metric command needs eval.command")
        return self


class TrafficEval(Strict):
    """A held-out slice of served traffic, a second eval set beside `eval`."""

    fraction: float = Field(gt=0, le=1)
    """Share of new traffic prompts held out, chosen from the prompt's key."""
    size: int = Field(gt=0)
    """The set stops growing here, so its answers stay cached between gates."""
    judge: Judge
    """Compares the champion's and the candidate's answers, both orders."""
    min_rows: int = Field(30, gt=0)
    """Below this the gate skips the set: a few rows give a falsely narrow interval."""


class Gate(Strict):
    margin: float = 0.01
    """Candidate must beat the champion by at least this much (absolute)."""
    max_rejections: int = Field(3, ge=1)
    """Train pauses after this many rejections in a row by the same champion with
    the same recipe. A new recipe, a new champion or a higher number resumes it."""


class TrafficLog(Strict):
    enabled: bool = True
    sink: str | None = None
    """Default: runs/<name>/traffic/*.jsonl. A URL sends records there (allow-remote only)."""


class Ollama(Strict):
    """Serve the champion through the local ollama: merged, converted to GGUF,
    quantized and created as an ollama model the first time it is served."""

    base_url: str = "http://127.0.0.1:11434"
    llama_cpp: Path
    """A llama.cpp checkout; its convert_hf_to_gguf.py writes the GGUF."""
    quantize: Path = Path("/usr/local/lib/ollama/llama-quantize")
    quant: str = "Q4_K_M"
    num_ctx: int = 16384
    """ollama silently drops the start of a longer prompt, which is where the
    system prompt and any retrieved text sit."""
    template: Path | None = None
    """An ollama (Go) chat template file, for when the model's own template
    does not render the way it was trained, such as Qwen3 with thinking off.
    The GGUF is then written without its own template, which ollama would
    otherwise prefer."""
    parameters: dict[str, str | int | float | list[str]] = {}
    """Modelfile PARAMETER lines (sampling, stop strings); a list repeats."""
    fill_sampling: bool = False
    """ollama's OpenAI endpoint uses temperature 1.0 and top_p 1.0 for a request
    that leaves them out, whatever the Modelfile says. When true, the proxy
    adds the ones set in `parameters` to such a request. A value the caller
    sent is kept."""


class Serve(Strict):
    engine: Literal["builtin", "vllm", "ollama"] = "builtin"
    """builtin: the backend's own server (mlx_lm.server, or transformers+PEFT
    for torch and cuda). ollama: see `Ollama`; streams and runs much faster.
    vllm: CUDA only, not built yet."""
    ollama: Ollama | None = None
    api_key_env: str | None = None
    """When set, the proxy refuses requests without this variable's value as a
    bearer token. Set it before the proxy is reachable from anywhere else."""
    host: str = "127.0.0.1"
    port: int = 8100
    backend_port: int | None = None
    """Port of the model server behind the logging proxy. Default: port + 1."""
    log: TrafficLog = TrafficLog()
    max_tokens: int = 512
    startup_timeout_s: float = 900.0
    shadow_queue: int = 100
    """Shadow requests waiting beyond this are refused with 429."""

    @model_validator(mode="after")
    def _ollama_needs_settings(self):
        if self.engine == "ollama" and self.ollama is None:
            raise ValueError("serve.engine ollama needs serve.ollama")
        return self


class SeedRange(Strict):
    start: int = Field(ge=0)
    count: int = Field(gt=0)

    def seeds(self) -> range:
        return range(self.start, self.start + self.count)


class RL(Strict):
    """Task rl-env: the model learns from rewards in an environment. Only
    `flywheel rl-check` reads this so far; docs/rl-plan.md has the rest."""

    environment: Literal["grid"]
    """A built-in environment; see `flywheel.envs`."""
    base_url: str | None = None
    """An environment server. Not built yet; the data policy already covers it."""
    train_seeds: SeedRange
    eval_seeds: SeedRange
    """Held out for the gate. Never played in training."""
    group_size: int = Field(8, ge=2)
    """Episodes played per training seed and compared with each other."""
    max_no_signal: float = Field(0.5, ge=0, lt=1)
    """Largest share of groups that may have no spread in reward. GRPO learns
    nothing from a group whose episodes all earn the same."""

    @model_validator(mode="after")
    def _eval_seeds_held_out(self):
        train, held_out = self.train_seeds.seeds(), self.eval_seeds.seeds()
        if train.start < held_out.stop and held_out.start < train.stop:
            raise ValueError("rl.train_seeds and rl.eval_seeds overlap; held-out seeds never train")
        return self


class Scoreboard(Strict):
    hourly_rate: float = 0.76
    """Rental-equivalent dollars per busy hour."""
    price_per_million_tokens: float = 3.0
    """What served tokens would have cost elsewhere."""
    hardware_cost: float = 6950.0


class Config(Strict):
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    task: Literal["lora-llm", "rl-env"] = "lora-llm"
    data_policy: DataPolicy = "local-only"
    base_model: str
    chat_template_kwargs: dict = {}
    """Passed to the tokenizer's chat template in training and serving, e.g.
    {enable_thinking: false} for Qwen3."""
    root: Path = Path(".")
    """Where data/, runs/ and artifacts/ live. Relative to the config's directory's parent."""
    sources: list[Source]
    labeler: Labeler = Labeler()
    train: Train
    eval: Eval | None = None
    """Required, except for task rl-env, which is scored on rl.eval_seeds."""
    traffic_eval: TrafficEval | None = None
    rl: RL | None = None
    """Task rl-env only."""
    gate: Gate = Gate()
    serve: Serve = Serve()
    scoreboard: Scoreboard = Scoreboard()

    @model_validator(mode="after")
    def _sections_fit_the_task(self):
        if self.task != "rl-env":
            if self.eval is None:
                raise ValueError(f"task {self.task} needs eval")
            if self.rl is not None:
                raise ValueError(f"task {self.task} does not use rl; set task: rl-env")
            return self
        if self.rl is None:
            raise ValueError("task rl-env needs rl")
        if self.sources or self.eval or self.traffic_eval:
            raise ValueError(
                "task rl-env trains on rl.train_seeds and is scored on rl.eval_seeds; "
                "leave sources empty and remove eval and traffic_eval"
            )
        return self

    @model_validator(mode="after")
    def _local_only(self):
        if self.data_policy != "local-only":
            return self
        urls = {
            "teacher labeler": self.labeler.teacher and self.labeler.teacher.base_url,
            "judge": self.eval and self.eval.judge and self.eval.judge.base_url,
            "traffic judge": self.traffic_eval and self.traffic_eval.judge.base_url,
            "environment": self.rl and self.rl.base_url,
            "ollama engine": self.serve.ollama and self.serve.ollama.base_url,
            "traffic log sink": self.serve.log.sink if _is_url(self.serve.log.sink) else None,
        }
        for purpose, url in urls.items():
            if url and not is_loopback_url(url):
                raise PolicyViolation(f"data_policy is local-only: remote {purpose} {url}")
        return self

    @property
    def data_dir(self) -> Path:
        return self.root / "data" / self.name

    @property
    def runs_dir(self) -> Path:
        return self.root / "runs" / self.name

    @property
    def artifacts_dir(self) -> Path:
        return self.root / "artifacts" / self.name

    @property
    def db_path(self) -> Path:
        return self.root / "runs" / "flywheel.db"


def _resolve(base: Path, path: Path) -> Path:
    path = path.expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def _is_url(value: str | None) -> bool:
    return bool(value) and "://" in value


MACHINE_ENV = {"backend": "FLYWHEEL_BACKEND", "python": "FLYWHEEL_PYTHON"}
"""The two settings that differ per machine, overridable from the environment
so one committed config runs everywhere."""


def load_config(path: Path) -> Config:
    raw = yaml.safe_load(Path(path).read_text())
    for key, var in MACHINE_ENV.items():
        if os.environ.get(var):
            raw.setdefault("train", {})[key] = os.environ[var]
    base = Path(path).resolve().parent.parent
    config = Config.model_validate(raw)
    root = config.root if config.root.is_absolute() else (base / config.root).resolve()
    resolved = {"root": root}
    for i, source in enumerate(config.sources):
        if isinstance(source, FileSource):
            config.sources[i] = FileSource(type="file", path=_resolve(base, source.path))
    if config.eval is not None:
        config.eval.path = _resolve(base, config.eval.path)
    if config.serve.ollama is not None:
        config.serve.ollama.llama_cpp = _resolve(base, config.serve.ollama.llama_cpp)
        config.serve.ollama.quantize = _resolve(base, config.serve.ollama.quantize)
        if config.serve.ollama.template is not None:
            config.serve.ollama.template = _resolve(base, config.serve.ollama.template)
    if config.train.python is not None:
        config.train.python = _resolve(base, config.train.python)
    return config.model_copy(update=resolved)
