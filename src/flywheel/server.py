"""Start, probe and stop a backend model server process."""

import subprocess
import time
from pathlib import Path

import httpx

from flywheel.backends import Backend
from flywheel.policy import require_loopback_bind


class ServerError(RuntimeError):
    pass


class ModelServer:
    def __init__(
        self,
        backend: Backend,
        adapter: Path | None,
        host: str,
        port: int,
        name: str,
        log_path: Path,
        startup_timeout_s: float,
    ):
        require_loopback_bind(host)
        self.command = backend.server_command(adapter, host, port, name)
        self.env = backend.env()
        self.url = f"http://{host}:{port}"
        self.log_path = log_path
        self.timeout = startup_timeout_s
        self.proc: subprocess.Popen | None = None

    def start(self) -> "ModelServer":
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(self.log_path, "a")  # noqa: SIM115 (lives as long as the process)
        self.proc = subprocess.Popen(
            self.command, stdout=log, stderr=subprocess.STDOUT, env=self.env, start_new_session=True
        )
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise ServerError(
                    f"model server exited {self.proc.returncode}; see {self.log_path}"
                )
            try:
                if httpx.get(f"{self.url}/v1/models", timeout=2).status_code == 200:
                    return self
            except httpx.HTTPError:
                pass
            time.sleep(1)
        self.stop()
        raise ServerError(f"model server not ready after {self.timeout}s; see {self.log_path}")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
