"""Checks before GPU work on a shared box.

On the Framework Desktop a ROCm training run beside a model server or a
loaded ollama model has hung the machine, so training refuses to start
beside either.
"""

import json
import os
import subprocess
import urllib.request
from pathlib import Path


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def running_servers(runs_root: Path) -> list[Path]:
    return _alive(runs_root, "serve.pid")


def running_trainers(runs_root: Path) -> list[Path]:
    return _alive(runs_root, "train.pid")


def _alive(runs_root: Path, name: str) -> list[Path]:
    alive = []
    for pidfile in runs_root.glob(f"*/{name}"):
        try:
            pid = int(pidfile.read_text().split()[0])
        except (ValueError, IndexError):
            continue
        if pid_alive(pid):
            alive.append(pidfile)
    return alive


def ollama_loaded(url: str = "http://127.0.0.1:11434/api/ps") -> list[str]:
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            return [m.get("name", "?") for m in json.load(response).get("models", [])]
    except OSError:
        return []


def power_profile() -> str | None:
    try:
        out = subprocess.run(["powerprofilesctl", "get"], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() or None


def problems(runs_root: Path) -> tuple[list[str], list[str]]:
    """(blocking problems, warnings)"""
    blocking, warnings = [], []
    for pidfile in running_servers(runs_root):
        blocking.append(f"a flywheel model server is running ({pidfile}); stop it first")
    if loaded := ollama_loaded():
        blocking.append(f"ollama has models loaded {loaded}; `ollama stop` them first")
    profile = power_profile()
    if profile not in (None, "balanced"):
        warnings.append(
            f"power profile is {profile}; `powerprofilesctl set balanced` for long runs"
        )
    return blocking, warnings
