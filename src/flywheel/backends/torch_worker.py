"""The torch backend's worker: LoRA training and an OpenAI-compatible server
with transformers + PEFT. Runs on ROCm or CUDA torch.

This file runs under the training venv's interpreter, which need not have
flywheel installed, so it imports only the standard library, torch,
transformers and peft.

    python torch_worker.py train SPEC.json
    python torch_worker.py serve SPEC.json
    python torch_worker.py merge SPEC.json
"""

import json
import math
import random
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def log(message: str) -> None:
    print(message, flush=True)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def device_map():
    import torch

    # One device, never "auto": auto spills layers to the CPU without saying so.
    return {"": 0} if torch.cuda.is_available() else "cpu"


def chunked_eager_attention(chunk):
    """Eager attention, `chunk` query rows at a time, each chunk checkpointed.

    Plain eager attention holds a heads x len x len score matrix in fp32 for
    the softmax: 18 GiB at 12k tokens for Qwen3-8B, more than the GPU has
    left beside the weights. Per chunk it is len / chunk times smaller, and
    the checkpoint keeps backward from saving every chunk's probabilities at
    once. The math per query row is unchanged.
    """
    import torch
    from torch.utils.checkpoint import checkpoint

    def one(module, query, key, value, mask, scaling, dropout):
        weights = torch.matmul(query, key.transpose(2, 3)) * scaling
        if mask is not None:
            if mask.dtype == torch.bool:
                weights = weights.masked_fill(~mask, torch.finfo(weights.dtype).min)
            else:
                weights = weights + mask
        weights = torch.nn.functional.softmax(weights, dim=-1, dtype=torch.float32)
        weights = weights.to(query.dtype)
        weights = torch.nn.functional.dropout(weights, p=dropout, training=module.training)
        return torch.matmul(weights, value)

    def attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        groups = module.num_key_value_groups
        key = key.repeat_interleave(groups, dim=1)
        value = value.repeat_interleave(groups, dim=1)
        parts = []
        for start in range(0, query.shape[2], chunk):
            q = query[:, :, start : start + chunk]
            mask = None
            if attention_mask is not None:
                mask = attention_mask[:, :, start : start + chunk, : key.shape[-2]]
            if torch.is_grad_enabled():
                part = checkpoint(
                    one, module, q, key, value, mask, scaling, dropout, use_reentrant=False
                )
            else:
                part = one(module, q, key, value, mask, scaling, dropout)
            parts.append(part)
        return torch.cat(parts, dim=2).transpose(1, 2).contiguous(), None

    return attention


def load_base(spec):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    attn = spec.get("attn", "eager")
    if spec.get("attention_chunk"):
        from transformers import AttentionInterface, AttentionMaskInterface
        from transformers.masking_utils import eager_mask

        attn = "chunked_eager"
        AttentionInterface.register(attn, chunked_eager_attention(spec["attention_chunk"]))
        AttentionMaskInterface.register(attn, eager_mask)
    tokenizer = AutoTokenizer.from_pretrained(spec["base_model"])
    model = AutoModelForCausalLM.from_pretrained(
        spec["base_model"],
        dtype=torch.bfloat16,
        attn_implementation=attn,
        device_map=device_map(),
    )
    return model, tokenizer


def encode(tokenizer, messages, template_kwargs):
    """Prompt ids (no loss) and answer ids (loss) for a row ending in the answer."""
    prompt = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True, **template_kwargs
    )
    full = tokenizer.apply_chat_template(messages, tokenize=False, **template_kwargs)
    if full.startswith(prompt):
        answer = full[len(prompt) :]
    else:
        # Templates such as Qwen3's with thinking off render the generation
        # prompt differently from a finished turn; end the answer with EOS.
        answer = messages[-1]["content"] + (tokenizer.eos_token or "")
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    answer_ids = tokenizer(answer, add_special_tokens=False).input_ids
    return prompt_ids, answer_ids


def prepare(tokenizer, path, max_len, template_kwargs):
    examples, skipped = [], 0
    for row in read_jsonl(path):
        prompt_ids, answer_ids = encode(tokenizer, row["messages"], template_kwargs)
        if len(prompt_ids) + len(answer_ids) > max_len:
            skipped += 1
            continue
        weight = float(row.get("weight", 1.0))
        if weight <= 0:
            raise ValueError(f"weight must be positive in {path}")
        examples.append((prompt_ids + answer_ids, len(answer_ids), weight))
    return examples, skipped


def answer_loss(model, ids, n_answer, reduction="mean"):
    import torch
    import torch.nn.functional as F

    ids = torch.tensor(ids, device=model.device)
    logits = model(input_ids=ids[None], logits_to_keep=n_answer + 1, use_cache=False).logits
    return F.cross_entropy(logits[0, :-1].float(), ids[-n_answer:], reduction=reduction)


def train(spec):
    import torch
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import get_cosine_schedule_with_warmup

    hp = spec["hyperparameters"]
    out = Path(spec["run_dir"])
    kwargs = spec.get("chat_template_kwargs", {})
    torch.manual_seed(hp["seed"])
    model, tokenizer = load_base(spec)
    train_rows, skipped = prepare(tokenizer, spec["train_file"], hp["max_seq_len"], kwargs)
    valid_rows, _ = prepare(tokenizer, spec["valid_file"], hp["max_seq_len"], kwargs)
    log(f"train rows {len(train_rows)} (skipped {skipped} over {hp['max_seq_len']} tokens)")
    if not train_rows:
        sys.exit("no training rows fit within max_seq_len")

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            r=hp["rank"],
            lora_alpha=hp["alpha"],
            lora_dropout=hp["dropout"],
            target_modules=hp["target_modules"],
            task_type="CAUSAL_LM",
        ),
    )
    accum = hp["batch_size"] * hp["grad_accum"]
    # Fixed over the training set: dividing by each batch's own weights would
    # cancel them, completely when a step holds one row.
    mean_weight = sum(weight for _, _, weight in train_rows) / len(train_rows)
    steps = hp["max_steps"] or math.ceil(len(train_rows) * hp["epochs"] / accum)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=hp["learning_rate"], weight_decay=0.0)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(steps * hp["warmup_ratio"]), steps)
    adapter = out / "adapter"
    resume = out / "resume.pt"
    done = 0
    if spec.get("init_adapter") and not resume.exists():
        set_peft_model_state_dict(
            model, load_file(Path(spec["init_adapter"]) / "adapter_model.safetensors")
        )
        log(f"starting from {spec['init_adapter']}")
    if resume.exists():
        saved = torch.load(resume, weights_only=False)
        if saved["spec"] != spec:
            sys.exit(f"{resume} belongs to a different spec; move it away to start over")
        set_peft_model_state_dict(model, load_file(adapter / "adapter_model.safetensors"))
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        done = saved["step"]
        log(f"resuming after step {done}/{steps}")

    rng = random.Random(hp["seed"])

    def stream():
        while True:
            order = list(range(len(train_rows)))
            rng.shuffle(order)
            yield from (train_rows[i] for i in order)

    rows = stream()
    # The shuffle is seeded, so skipping what finished steps consumed puts a
    # resumed run exactly where the stopped one was.
    for _ in range(done * accum):
        next(rows)
    model.train()
    started, loss = time.time(), float("nan")
    for step in range(done + 1, steps + 1):
        loss = 0.0
        batch = [next(rows) for _ in range(accum)]
        scales = [weight / (mean_weight * accum) for _, _, weight in batch]
        for (ids, n_answer, _weight), scale in zip(batch, scales, strict=True):
            micro = answer_loss(model, ids, n_answer) * scale
            micro.backward()
            loss += micro.item()
        # The limit follows the step's weight (1.0 without weights), or clipping
        # would shrink a heavy step back to the size of a light one.
        torch.nn.utils.clip_grad_norm_(params, sum(scales))
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        log(json.dumps({"step": step, "steps": steps, "loss": round(loss, 4)}))
        if step % hp["save_steps"] == 0 or step == steps:
            model.save_pretrained(adapter)
            state = {
                "spec": spec,
                "step": step,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            }
            torch.save(state, out / "resume.tmp")
            (out / "resume.tmp").replace(resume)

    model.eval()
    valid_loss = None
    if valid_rows:
        total, tokens = 0.0, 0
        with torch.no_grad():
            for ids, n_answer, _weight in valid_rows:
                total += answer_loss(model, ids, n_answer, reduction="sum").item()
                tokens += n_answer
        valid_loss = total / tokens
    tokenizer.save_pretrained(adapter)
    metrics = {
        "steps": steps,
        "steps_timed": steps - done,
        "train_rows": len(train_rows),
        "skipped_too_long": skipped,
        "final_train_loss": loss,
        "valid_loss": valid_loss,
        "seconds": time.time() - started,
        "peak_gib": torch.cuda.max_memory_allocated() / 2**30
        if torch.cuda.is_available()
        else None,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log(f"done: {json.dumps(metrics)}")


def serve(spec):
    """POST /v1/chat/completions, GET /v1/models and /health on 127.0.0.1."""
    import torch

    if spec["host"] not in {"127.0.0.1", "localhost", "::1"}:
        sys.exit("model servers bind to loopback only")
    model, tokenizer = load_base(spec)
    if spec.get("adapter"):
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, spec["adapter"])
    model.eval()
    kwargs = spec.get("chat_template_kwargs", {})
    name = spec["model_name"]
    lock = threading.Lock()

    def complete(body):
        prompt = tokenizer.apply_chat_template(
            body["messages"], tokenize=False, add_generation_prompt=True, **kwargs
        )
        ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        max_tokens = int(body.get("max_tokens") or spec["max_tokens"])
        temperature = float(body.get("temperature") or 0.0)
        sampling = {"do_sample": temperature > 0}
        if temperature > 0:
            sampling["temperature"] = temperature
        with lock, torch.no_grad():
            out = model.generate(
                **ids,
                max_new_tokens=max_tokens,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                **sampling,
            )
        new = out[0][ids["input_ids"].shape[1] :]
        text = tokenizer.decode(new, skip_special_tokens=True).strip()
        n_prompt, n_new = ids["input_ids"].shape[1], len(new)
        return {
            "id": f"chatcmpl-{time.time_ns()}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "length" if n_new >= max_tokens else "stop",
                }
            ],
            "usage": {
                "prompt_tokens": n_prompt,
                "completion_tokens": n_new,
                "total_tokens": n_prompt + n_new,
            },
        }

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status, payload):
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"status": "ok"})
            elif self.path.startswith("/v1/models"):
                self._send(200, {"object": "list", "data": [{"id": name, "object": "model"}]})
            else:
                self._send(404, {"error": "not_found"})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self._send(404, {"error": "not_found"})
                return
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            if body.get("stream"):
                self._send(400, {"error": "stream_not_supported"})
                return
            self._send(200, complete(body))

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer((spec["host"], spec["port"]), Handler)
    log(f"serving {name} on http://{spec['host']}:{spec['port']}")
    server.serve_forever()


def merge(spec):
    """The base with the adapter (if any) merged in, saved as plain safetensors
    for llama.cpp's converter."""
    model, tokenizer = load_base(spec)
    if spec.get("adapter"):
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, spec["adapter"]).merge_and_unload()
    model.save_pretrained(spec["out"], max_shard_size="2GB", safe_serialization=True)
    if spec["drop_chat_template"]:
        tokenizer.chat_template = None
    tokenizer.save_pretrained(spec["out"])
    log(f"merged into {spec['out']}")


if __name__ == "__main__":
    command, spec_path = sys.argv[1], sys.argv[2]
    spec = json.loads(Path(spec_path).read_text())
    {"train": train, "serve": serve, "merge": merge}[command](spec)
