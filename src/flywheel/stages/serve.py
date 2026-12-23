"""serve: run the champion behind the logging proxy on 127.0.0.1.

`flywheel run --stage serve` serves until stopped (SIGTERM, Ctrl-C,
`flywheel stop`, or `--for SECONDS`). Inside `--stage all` it only checks:
start, answer one probe request through the proxy, stop.
"""

import os
import signal
import threading
import time

import httpx

from flywheel import preflight
from flywheel.backends import get_backend
from flywheel.ollama_engine import OllamaServer, sampling_defaults
from flywheel.proxy import PROBE_HEADER, TrafficLog, make_proxy
from flywheel.refs import adapter_for
from flywheel.server import ModelServer
from flywheel.sources import traffic_dir
from flywheel.stages import Context, recorded


def pidfile(ctx: Context):
    return ctx.config.runs_dir / "serve.pid"


@recorded("serve")
def serve(ctx: Context, check: bool = False, seconds: float | None = None) -> dict:
    cfg, reg = ctx.config, ctx.registry
    if trainers := preflight.running_trainers(cfg.root / "runs"):
        raise RuntimeError(f"a training run is in progress ({trainers[0]}); not serving beside it")
    ref = reg.champion(cfg.name)
    log_cfg = cfg.serve.log
    traffic = None
    if log_cfg.enabled:
        traffic = TrafficLog(traffic_dir(cfg), log_cfg.sink, cfg.data_policy)
    api_key = None
    if cfg.serve.api_key_env:
        api_key = os.environ.get(cfg.serve.api_key_env)
        if not api_key:
            raise RuntimeError(f"serve.api_key_env names {cfg.serve.api_key_env}, which is not set")
    defaults = {}
    if cfg.serve.engine == "ollama":
        defaults = sampling_defaults(cfg.serve.ollama)
        server = OllamaServer(ctx, ref)
        model_name = server.model
    else:
        model_name = f"{cfg.name}:{ref}"
        server = ModelServer(
            get_backend(cfg),
            adapter_for(ctx, ref),
            "127.0.0.1",
            cfg.serve.backend_port or cfg.serve.port + 1,
            model_name,
            cfg.runs_dir / "serve" / "server.log",
            cfg.serve.startup_timeout_s,
        )
    session = None
    proxy = None
    try:
        server.start()
        session = reg.start_serve(cfg.name, ref)

        def on_served(prompt_tokens, completion_tokens):
            reg.add_served(session, prompt_tokens, completion_tokens)

        proxy = make_proxy(
            cfg.serve.host, cfg.serve.port, server.url, model_name,
            traffic, on_served, api_key, cfg.serve.shadow_queue, defaults,
        )  # fmt: skip
        threading.Thread(target=proxy.serve_forever, daemon=True).start()
        url = f"http://{cfg.serve.host}:{cfg.serve.port}/v1"
        pidfile(ctx).parent.mkdir(parents=True, exist_ok=True)
        pidfile(ctx).write_text(f"{os.getpid()}\n")
        ctx.log(f"serve: {ref} at {url}")
        if check:
            response = httpx.post(
                f"{url}/chat/completions",
                json={"messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 16},
                headers={
                    PROBE_HEADER: "1",
                    **({"Authorization": f"Bearer {api_key}"} if api_key else {}),
                },
                timeout=cfg.serve.startup_timeout_s,
            )
            response.raise_for_status()
            reply = response.json()["choices"][0]["message"]["content"]
            ctx.log(f"serve: probe answered {reply[:60]!r}")
            return {"ref": ref, "checked": True}
        wait_for_stop(seconds)
        return {"ref": ref, "seconds": seconds}
    finally:
        if proxy is not None:
            proxy.shutdown()
            proxy.server_close()
        server.stop()
        if session is not None:
            reg.end_serve(session)
        pidfile(ctx).unlink(missing_ok=True)


def wait_for_stop(seconds: float | None) -> None:
    stop = threading.Event()
    previous = signal.signal(signal.SIGTERM, lambda *_: stop.set())
    try:
        deadline = None if seconds is None else time.monotonic() + seconds
        while not stop.is_set():
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                break
            stop.wait(1 if remaining is None else min(1, remaining))
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGTERM, previous)


def stop_serving(ctx: Context) -> bool:
    path = pidfile(ctx)
    if not path.exists():
        return False
    pid = int(path.read_text().split()[0])
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        path.unlink(missing_ok=True)
        return False
    return True
