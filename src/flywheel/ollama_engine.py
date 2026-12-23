"""The ollama serve engine: export a ref to an ollama model, then keep it
loaded while serving and unload it after, so the night's train preflight
finds the GPU free.

Export runs the torch worker to merge the adapter into the base, llama.cpp's
converter to write a bf16 GGUF, and ollama's quantizer, then `ollama create`,
which reruns on every start (it is quick) so a changed Modelfile applies.
The merged weights and the bf16 GGUF are deleted once the quantized GGUF
exists: they are twice and four times its size.
"""

import contextlib
import json
import shutil
import subprocess

import httpx

from flywheel.backends import WORKER, get_backend
from flywheel.config import Ollama
from flywheel.policy import require_allowed
from flywheel.refs import adapter_for
from flywheel.stages import Context


def tag(ctx: Context, ref: str) -> str:
    return f"flywheel-{ctx.config.name}:{ref}"


def export(ctx: Context, ref: str) -> str:
    cfg, ol = ctx.config, ctx.config.serve.ollama
    out = cfg.artifacts_dir / "export" / ref
    merged, wide, gguf = out / "merged", out / "model-bf16.gguf", out / f"model-{ol.quant}.gguf"
    out.mkdir(parents=True, exist_ok=True)
    backend = get_backend(cfg)
    if not gguf.exists():
        adapter = adapter_for(ctx, ref)
        spec = {
            "base_model": cfg.base_model,
            "adapter": str(adapter) if adapter else None,
            "out": str(merged),
            "attn": "eager",
            "drop_chat_template": ol.template is not None,
        }
        (out / "merge.json").write_text(json.dumps(spec))
        ctx.log(f"export: merging {ref}")
        run([backend.python, str(WORKER), "merge", str(out / "merge.json")], backend.env())
        ctx.log("export: converting to GGUF")
        convert = ol.llama_cpp / "convert_hf_to_gguf.py"
        run(
            [backend.python, str(convert), str(merged), "--outtype", "bf16", "--outfile", str(wide)]
        )
        ctx.log(f"export: quantizing to {ol.quant}")
        run([str(ol.quantize), str(wide), str(gguf), ol.quant])
        shutil.rmtree(merged, ignore_errors=True)
        wide.unlink(missing_ok=True)
    modelfile = out / "Modelfile"
    modelfile.write_text(modelfile_text(gguf, ol))
    run(["ollama", "create", tag(ctx, ref), "-f", str(modelfile)])
    ctx.log(f"export: {tag(ctx, ref)} created from {gguf}")
    return tag(ctx, ref)


def modelfile_text(gguf, ol) -> str:
    lines = [f"FROM {gguf}", f"PARAMETER num_ctx {ol.num_ctx}"]
    for key, value in ol.parameters.items():
        for v in value if isinstance(value, list) else [value]:
            lines.append(f"PARAMETER {key} {json.dumps(v) if isinstance(v, str) else v}")
    if ol.template is not None:
        lines.append(f'TEMPLATE """{ol.template.read_text()}"""')
    return "\n".join(lines) + "\n"


def sampling_defaults(ol: Ollama) -> dict:
    """What the proxy adds to a request that leaves it out. Only temperature
    and top_p: ollama's OpenAI endpoint replaces a missing one with 1.0, while
    other Modelfile parameters (top_k, stop) still apply."""
    if not ol.fill_sampling:
        return {}
    return {k: ol.parameters[k] for k in ("temperature", "top_p") if k in ol.parameters}


def run(command: list[str], env: dict | None = None) -> None:
    done = subprocess.run(command, capture_output=True, text=True, env=env)
    if done.returncode != 0:
        tail = (done.stdout + done.stderr)[-2000:]
        raise RuntimeError(f"{command[0]} exited {done.returncode}:\n{tail}")


class OllamaServer:
    """ModelServer's interface over the ollama daemon."""

    def __init__(self, ctx: Context, ref: str):
        self.base = ctx.config.serve.ollama.base_url
        require_allowed(ctx.config.data_policy, self.base, "ollama engine")
        self.ctx, self.ref = ctx, ref
        self.url = self.base
        self.model = tag(ctx, ref)

    def start(self) -> "OllamaServer":
        export(self.ctx, self.ref)
        timeout = self.ctx.config.serve.startup_timeout_s
        httpx.post(
            f"{self.base}/api/generate",
            json={"model": self.model, "keep_alive": -1},
            timeout=timeout,
        ).raise_for_status()
        return self

    def stop(self) -> None:
        with contextlib.suppress(httpx.HTTPError):
            httpx.post(
                f"{self.base}/api/generate", json={"model": self.model, "keep_alive": 0}, timeout=30
            )
