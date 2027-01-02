"""flywheel doctor: what a config needs from this machine, and what to fix.

Reads files and probes the backend interpreter and local ports; it makes no
network call beyond the existing loopback preflight.
"""

import socket
import subprocess
from pathlib import Path

from flywheel import preflight
from flywheel.backends import get_backend
from flywheel.config import Config, FileSource
from flywheel.evalset import load_eval
from flywheel.tasks import get_task

PROBES = {
    "torch": "import torch, transformers, peft; "
    "print('gpu' if torch.cuda.is_available() else 'cpu', torch.version.hip or torch.version.cuda)",
    "mlx": "import mlx.core as mx, mlx_lm; print(mx.default_device())",
}
PROBES["cuda"] = PROBES["torch"]


def port_free(port: int) -> bool:
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def probe_backend(config: Config) -> tuple[bool, str]:
    python = str(config.train.python) if config.train.python else None
    if python and not Path(python).exists():
        return False, f"train.python {python} does not exist (or set FLYWHEEL_PYTHON)"
    command = [python or "python3", "-c", PROBES[config.train.backend]]
    try:
        out = subprocess.run(command, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, f"{config.train.backend} interpreter did not run: {e}"
    if out.returncode != 0:
        last = (out.stderr.strip().splitlines() or ["no output"])[-1]
        return False, f"{config.train.backend} imports failed under {command[0]}: {last}"
    found = out.stdout.strip()
    if found.startswith("cpu"):
        return False, f"{config.train.backend} sees no GPU under {command[0]} ({found})"
    return True, f"{config.train.backend} under {command[0]}: {found}"


def checks(config: Config) -> list[tuple[bool, str]]:
    results = [probe_backend(config)]
    for source in config.sources:
        if isinstance(source, FileSource):
            ok = source.path.exists()
            results.append((ok, f"source {source.path}" + ("" if ok else " does not exist")))
    try:
        evals = load_eval(config, get_task(config.task))
        results.append((True, f"eval set: {len(evals.rows)} rows from {config.eval.path}"))
    except (OSError, ValueError) as e:
        results.append((False, f"eval set: {e}"))
    backend_port = config.serve.backend_port or config.serve.port + 1
    for port in (config.serve.port, backend_port):
        ok = port_free(port)
        results.append((ok, f"port {port} on 127.0.0.1 " + ("free" if ok else "in use")))
    blocking, warnings = preflight.problems(config.root / "runs", get_backend(config))
    results += [(False, b) for b in blocking] + [(True, f"warning: {w}") for w in warnings]
    results.append((True, f"data_policy {config.data_policy}"))
    return results
