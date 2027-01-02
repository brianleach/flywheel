"""Trainer and server backends.

A backend turns a run directory holding train.jsonl and valid.jsonl into an
adapter, and turns a base model plus an optional adapter into an
OpenAI-compatible server on 127.0.0.1. Work runs in a subprocess under the
backend's own interpreter (`train.python`), so flywheel itself never imports
torch or mlx, and every stage hands its GPU memory back when it exits.
"""

import json
import math
import os
import re
import subprocess
import sys
import time
from abc import ABC, abstractmethod
from pathlib import Path

from flywheel.config import Config

WORKER = Path(__file__).parent / "torch_worker.py"
KFD_PROCESSES = Path("/sys/class/kfd/kfd/proc")
MLX_PROGRESS = re.compile(r"^\s*\d+\s+(val\s+)?[\d.]+\s|Iter \d+")


class BackendError(RuntimeError):
    pass


class Backend(ABC):
    name: str

    def __init__(self, config: Config):
        self.config = config
        self.python = str(config.train.python or sys.executable)

    def env(self) -> dict[str, str]:
        return {**os.environ, **self.config.train.env}

    def gpu_pids(self) -> list[int]:
        """Processes holding GPU memory, whoever started them. Empty when this
        machine cannot say."""
        return []

    def steps(self, train_rows: int) -> int:
        hp = self.config.train.hyperparameters
        if hp.max_steps:
            return hp.max_steps
        return max(1, math.ceil(train_rows * hp.epochs / (hp.batch_size * hp.grad_accum)))

    @abstractmethod
    def train_command(self, run_dir: Path, steps: int, init_adapter: Path | None) -> list[str]:
        """Write whatever the backend needs into run_dir and return the command.
        init_adapter: start from these adapter weights instead of a fresh adapter."""

    @abstractmethod
    def read_metrics(self, run_dir: Path, log_text: str) -> dict: ...

    @abstractmethod
    def adapter_path(self, run_dir: Path) -> Path: ...

    @abstractmethod
    def server_command(self, adapter: Path | None, host: str, port: int, name: str) -> list[str]:
        """A command that serves the base model (plus adapter) until killed."""

    def train(self, run_dir: Path, steps: int, init_adapter: Path | None, log) -> dict:
        command = self.train_command(run_dir, steps, init_adapter)
        log_path = run_dir / "train.log"
        started = time.time()
        with open(log_path, "a") as out:
            proc = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=self.env()
            )
            for line in proc.stdout:
                out.write(line)
                out.flush()
                if '"step"' in line or "done" in line or MLX_PROGRESS.match(line):
                    log(f"train: {line.rstrip()}")
            code = proc.wait()
        if code != 0:
            tail = "".join(log_path.read_text().splitlines(keepends=True)[-20:])
            raise BackendError(f"{self.name} training exited {code}; see {log_path}\n{tail}")
        metrics = self.read_metrics(run_dir, log_path.read_text())
        # Wall time, model load included, for backends that do not time their
        # own steps; train.max_hours reads it.
        metrics.setdefault("seconds", time.time() - started)
        metrics.setdefault("steps_timed", steps)
        return metrics


class TorchBackend(Backend):
    """transformers + PEFT on ROCm or CUDA torch."""

    name = "torch"

    def gpu_pids(self) -> list[int]:
        """From the ROCm kernel driver, which lists a process once it opens the
        GPU, so one that holds no memory is left out."""
        pids = []
        for process in KFD_PROCESSES.glob("[0-9]*"):
            try:
                used = sum(int(f.read_text()) for f in process.glob("vram_*"))
            except OSError:  # it exited while being read
                continue
            if used > 0:
                pids.append(int(process.name))
        return sorted(pids)

    def spec(self, **extra) -> dict:
        return {
            "base_model": self.config.base_model,
            "chat_template_kwargs": self.config.chat_template_kwargs,
            "attn": "eager",
            "attention_chunk": self.config.train.attention_chunk,
            **extra,
        }

    def train_command(self, run_dir: Path, steps: int, init_adapter: Path | None) -> list[str]:
        if self.config.train.method == "qlora":
            raise NotImplementedError(
                "QLoRA on the torch backend needs bitsandbytes for this GPU, which is unproven on "
                "ROCm gfx1151 and on aarch64 CUDA. Use method: lora, or the mlx backend."
            )
        hp = self.config.train.hyperparameters.model_dump()
        hp["max_steps"] = steps
        spec = self.spec(
            run_dir=str(run_dir),
            init_adapter=str(init_adapter) if init_adapter else None,
            train_file=str(run_dir / "data" / "train.jsonl"),
            valid_file=str(run_dir / "data" / "valid.jsonl"),
            hyperparameters=hp,
        )
        (run_dir / "spec.json").write_text(json.dumps(spec, indent=2))
        return [self.python, str(WORKER), "train", str(run_dir / "spec.json")]

    def read_metrics(self, run_dir: Path, log_text: str) -> dict:
        return json.loads((run_dir / "metrics.json").read_text())

    def adapter_path(self, run_dir: Path) -> Path:
        return run_dir / "adapter"

    def server_command(self, adapter: Path | None, host: str, port: int, name: str) -> list[str]:
        if self.config.serve.engine == "vllm" and self.name == "torch":
            raise NotImplementedError(
                "vLLM serving is cuda-only and not built; use engine: builtin"
            )
        spec_dir = self.config.runs_dir / "serve"
        spec_dir.mkdir(parents=True, exist_ok=True)
        spec_path = spec_dir / f"spec-{port}.json"
        spec = self.spec(
            adapter=str(adapter) if adapter else None,
            host=host,
            port=port,
            model_name=name,
            max_tokens=self.config.serve.max_tokens,
        )
        spec_path.write_text(json.dumps(spec, indent=2))
        return [self.python, str(WORKER), "serve", str(spec_path)]


# mlx-lm names LoRA targets by their path inside a layer.
MLX_KEYS = {
    "q_proj": "self_attn.q_proj",
    "k_proj": "self_attn.k_proj",
    "v_proj": "self_attn.v_proj",
    "o_proj": "self_attn.o_proj",
    "gate_proj": "mlp.gate_proj",
    "up_proj": "mlp.up_proj",
    "down_proj": "mlp.down_proj",
}


class MlxBackend(Backend):
    """mlx-lm on Apple silicon. Written against mlx-lm 0.32.2 (its lora.py
    CONFIG_DEFAULTS and server.py argparse); not yet run on hardware."""

    name = "mlx"

    def train(self, run_dir: Path, steps: int, init_adapter: Path | None, log) -> dict:
        with open(run_dir / "data" / "train.jsonl") as f:
            if any(json.loads(line).get("weight", 1) != 1 for line in f):
                raise BackendError(
                    "the mlx backend cannot apply row weights and would train every row equally. "
                    "Remove meta.weight from the data, or train on the torch backend."
                )
        return super().train(run_dir, steps, init_adapter, log)

    def train_command(self, run_dir: Path, steps: int, init_adapter: Path | None) -> list[str]:
        import yaml

        hp = self.config.train.hyperparameters
        model = self.base_model()
        adapter = self.adapter_path(run_dir)
        settings = {
            "model": model,
            "train": True,
            "data": str(run_dir / "data"),
            "fine_tune_type": "lora",
            "seed": hp.seed,
            "num_layers": hp.num_layers,
            "batch_size": hp.batch_size,
            "grad_accumulation_steps": hp.grad_accum,
            "iters": steps,
            "learning_rate": hp.learning_rate,
            "adapter_path": str(adapter),
            "save_every": hp.save_steps,
            "max_seq_length": hp.max_seq_len,
            "grad_checkpoint": True,
            "mask_prompt": True,
            "lora_parameters": {
                "keys": [MLX_KEYS.get(m, m) for m in hp.target_modules],
                "rank": hp.rank,
                "scale": hp.alpha / hp.rank,
                "dropout": hp.dropout,
            },
        }
        if (adapter / "adapters.safetensors").exists():
            # mlx-lm resumes the weights, not the step count or optimizer.
            settings["resume_adapter_file"] = str(adapter / "adapters.safetensors")
        elif init_adapter:
            settings["resume_adapter_file"] = str(init_adapter / "adapters.safetensors")
        (run_dir / "mlx-lora.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
        return [self.python, "-m", "mlx_lm", "lora", "--config", str(run_dir / "mlx-lora.yaml")]

    def base_model(self) -> str:
        """QLoRA trains and serves on a 4-bit copy of the base."""
        if self.config.train.method != "qlora":
            return self.config.base_model
        out = self.config.artifacts_dir / "base-4bit"
        if not (out / "config.json").exists():
            command = [
                self.python, "-m", "mlx_lm", "convert",
                "--hf-path", self.config.base_model, "--mlx-path", str(out), "-q",
            ]  # fmt: skip
            subprocess.run(command, check=True, env=self.env())
        return str(out)

    def read_metrics(self, run_dir: Path, log_text: str) -> dict:
        def last(*patterns):
            for pattern in patterns:
                if found := re.findall(pattern, log_text, re.MULTILINE):
                    return float(found[-1])
            return None

        # mlx-lm 0.32 prints a table ("  10    1.234 ↓    512    5.0k" and
        # "  10    val 2.500    1.00s"); older releases print "Iter 10: Train loss".
        return {
            "final_train_loss": last(r"^\s*\d+\s+([\d.]+)\s+\S", r"[Tt]rain loss[:\s]+([\d.]+)"),
            "valid_loss": last(r"^\s*\d+\s+val\s+([\d.]+)", r"[Vv]al loss[:\s]+([\d.]+)"),
        }

    def adapter_path(self, run_dir: Path) -> Path:
        return run_dir / "adapters"

    def server_command(self, adapter: Path | None, host: str, port: int, name: str) -> list[str]:
        if self.config.serve.engine != "builtin":
            raise NotImplementedError("the mlx backend serves with mlx_lm.server (engine: builtin)")
        command = [
            self.python, "-m", "mlx_lm", "server", "--model", self.base_model(),
            "--host", host, "--port", str(port),
            "--chat-template-args", json.dumps(self.config.chat_template_kwargs),
            "--max-tokens", str(self.config.serve.max_tokens),
        ]  # fmt: skip
        if adapter:
            command += ["--adapter-path", str(adapter)]
        return command


class CudaBackend(TorchBackend):
    """NVIDIA GPUs: a DGX Spark (aarch64, CUDA 13) or a rented x86 GPU.

    Training is the torch backend's PEFT path unchanged: it runs on any torch
    that sees a GPU through torch.cuda, which is how it already runs on ROCm.
    What is not built is marked NotImplementedError below. docs/backends.md
    says what the Spark needs before each piece can be turned on.
    """

    name = "cuda"

    def gpu_pids(self) -> list[int]:
        command = ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]
        try:
            out = subprocess.run(command, capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            return []
        return sorted({int(line) for line in out.stdout.split() if line.isdigit()})

    def server_command(self, adapter: Path | None, host: str, port: int, name: str) -> list[str]:
        if self.config.serve.engine == "vllm":
            raise NotImplementedError(
                "vLLM serving is not built. It needs a vLLM build for this machine (aarch64 "
                "CUDA 13 on a Spark), the LoRA adapter served with --enable-lora, and a check "
                "that its answers match the builtin server's. Use serve.engine: builtin."
            )
        return super().server_command(adapter, host, port, name)


BACKENDS: dict[str, type[Backend]] = {
    "torch": TorchBackend,
    "cuda": CudaBackend,
    "mlx": MlxBackend,
}


def get_backend(config: Config) -> Backend:
    return BACKENDS[config.train.backend](config)
