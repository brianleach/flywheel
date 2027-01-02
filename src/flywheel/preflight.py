"""Checks before GPU work on a shared box.

On the Framework Desktop a ROCm training run beside a model server or a
loaded ollama model has hung the machine, so training refuses to start
beside either, or beside any other program that holds GPU memory.
"""

import json
import os
import subprocess
import urllib.request
from pathlib import Path

from flywheel.backends import Backend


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


def gpu_users(backend: Backend) -> list[str]:
    """Programs holding GPU memory, as "name (pid N)"."""
    users = []
    for pid in backend.gpu_pids():
        # The driver can list a model server for a moment after it has exited.
        if not pid_alive(pid):
            continue
        try:
            name = Path(f"/proc/{pid}/comm").read_text().strip()
        except OSError:
            name = "a program"
        users.append(f"{name} (pid {pid})")
    return users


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


def problems(runs_root: Path, backend: Backend) -> tuple[list[str], list[str]]:
    """(blocking problems, warnings)"""
    blocking, warnings = [], []
    for pidfile in running_servers(runs_root):
        blocking.append(f"a flywheel model server is running ({pidfile}); stop it first")
    if loaded := ollama_loaded():
        blocking.append(f"ollama has models loaded {loaded}; `ollama stop` them first")
    if users := gpu_users(backend):
        blocking.append(f"the GPU is in use by {', '.join(users)}; wait for it or stop it first")
    profile = power_profile()
    if profile not in (None, "balanced"):
        warnings.append(
            f"power profile is {profile}; `powerprofilesctl set balanced` for long runs"
        )
    return blocking, warnings
