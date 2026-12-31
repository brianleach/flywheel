# Backends and hardware

A backend trains an adapter and serves a base model plus adapter on
127.0.0.1. Each one runs in a subprocess under its own interpreter
(`train.python`), so flywheel's own environment never needs torch or mlx,
and a stage hands the GPU back when it exits.

| `train.backend` | Hardware | Training | Serving (`serve.engine: builtin`) | Status |
|---|---|---|---|---|
| `torch` | AMD ROCm (Framework Desktop, Strix Halo gfx1151) | transformers + PEFT LoRA, bf16, eager attention, gradient checkpointing | transformers + PEFT server (`backends/torch_worker.py`) | Run here: smoke end to end, Insert Coin |
| `cuda` | NVIDIA: DGX Spark (aarch64, CUDA 13) or a rented GPU | the same PEFT code as `torch` | the same server; `engine: vllm` raises NotImplementedError | Skeleton: not run on NVIDIA yet |
| `mlx` | Apple silicon | `mlx_lm lora` with a generated YAML config, LoRA or QLoRA | `mlx_lm server --adapter-path` | Written against mlx-lm 0.32.2's source; not run on a Mac yet |

## Row weights

A row with `meta.weight` counts that many times in training. A row without
one counts once.

```json
{"messages": [...], "meta": {"weight": 12}}
```

- **`torch` and `cuda`:** each row's loss is multiplied by its weight over
  the mean weight of the training set, so a row of weight 12 pulls 12 times
  as hard as a row of weight 1 whatever `batch_size` and `grad_accum` are, and
  the average step stays the size of an unweighted one. Weights must be above
  0. The gradient clipping limit scales with the weight in the step. AdamW
  still adapts its step size to recent gradients, so treat a weight as pull on
  the gradient, not as an exact copy count. The logged training loss is
  weighted; the validation loss is not.
- **`mlx`:** weighted rows are refused, because `mlx_lm lora` has no per-row
  weight. Remove the weights or train on `torch`.

**Weighted runs made before 2026-12-31 used weaker weights than configured.**
The trainer divided by the weights of each step's own rows, so weights did
nothing with `batch_size` x `grad_accum` of 1 and were diluted at other sizes.
For one row of weight 12 among 63 of weight 1:

| `batch_size` x `grad_accum` | Pull before | Pull now |
|---|---|---|
| 1 | 1.0 | 12.0 |
| 4 | 3.3 | 12.0 |
| 16 | 7.9 | 12.0 |
| 64 (the whole set) | 12.0 | 12.0 |

Runs without weights are unaffected. A finished run keeps its id, so the train
stage calls it already trained: change `hyperparameters.seed` to train it again
with the full weights. Do the same for a weighted run that was interrupted
before the fix, or it finishes with a mix of both.

## torch (ROCm)

The torch worker is plain PyTorch, so ROCm needs no special code: ROCm torch
answers to `torch.cuda`. Point `train.python` at a venv holding a ROCm torch
build for the GPU plus `transformers`, `peft`, `accelerate` and
`safetensors` (the `torch` extra lists them). On the Framework Desktop that
is `~/venvs/lora-rocm72` (torch 2.11 for ROCm 7.2, transformers 5.23,
peft 0.21).

QLoRA is refused: bitsandbytes on gfx1151 is unproven.

Box rules (see CLAUDE.md): `powerprofilesctl set balanced`, no ollama model
loaded and no llama.cpp Vulkan server during training (the preflight
enforces the server and ollama parts), and
`PYTORCH_ALLOC_CONF=expandable_segments:True` in `train.env`.

## cuda (NVIDIA, DGX Spark)

Training reuses the torch worker unchanged. The boundary of what is built:

- **Built:** LoRA training and the builtin server, through the same code
  that runs on ROCm.
- **NotImplementedError:** `serve.engine: vllm`, and `method: qlora`.

What a Spark needs before its first run, in order:

1. **A torch build for aarch64 + CUDA 13 that supports the GB10 GPU.** Use the
   PyTorch wheel index for CUDA 13 (`cu130`) or NVIDIA's PyTorch container.
   Check that `torch.cuda.is_available()` is true and that
   `torch.cuda.get_device_capability()` is listed in
   `torch.cuda.get_arch_list()`. A wheel without kernels for the GPU's
   architecture imports fine and fails at the first kernel.
2. **transformers, peft, accelerate, safetensors.** These are pure Python;
   `uv pip install` the `cuda` extra into that venv. Watch for any compiled
   dependency without an aarch64 wheel.
3. **Attention.** The worker uses eager attention, which runs everywhere.
   `sdpa` is faster on NVIDIA and can be tried once eager works. Eager
   holds a heads x length x length fp32 score matrix: for Qwen3-8B at 12k
   tokens that is 18 GiB, which ran a 64 GiB Strix Halo out of memory.
   `train.attention_chunk: 2048` computes it 2048 query rows at a time,
   each chunk checkpointed; the same rows then peaked at 33 GiB.
4. **Smoke.** `train.backend: cuda`, `train.python` at the new venv, then
   `flywheel run -c configs/smoke.yaml --stage all`. Record the run in the
   README with seconds per step and peak memory.
5. **QLoRA (optional).** Needs bitsandbytes with aarch64 CUDA 13 kernels.
   Wire `BitsAndBytesConfig` into `load_base` in the worker, then lift the
   NotImplementedError in `TorchBackend.train_command` for cuda only.
6. **vLLM (optional, for serving throughput).** Needs a vLLM build for
   aarch64 CUDA 13. Serve the base with `--enable-lora` and the adapter as a
   LoRA module, bound to 127.0.0.1, and check that its answers on the eval
   set match the builtin server's before switching `serve.engine`.
   Implement it in `CudaBackend.server_command`.

The Spark has 128 GB of unified memory, like the Framework Desktop, so the
same model sizes fit; the differences to expect are speed (CUDA kernels,
bf16 tensor cores) and the aarch64 wheel gaps above.

## mlx (Apple silicon)

`uv sync --extra mlx`, `train.backend: mlx`, and leave `train.python`
unset. The backend writes `mlx-lora.yaml` (mlx-lm's `lora_parameters` keys,
`mask_prompt: true`, `grad_checkpoint: true`) and runs
`python -m mlx_lm lora --config`. `method: qlora` first converts the base
with `mlx_lm convert -q` into `artifacts/<model>/base-4bit` and trains and
serves on that.

mlx-lm resumes adapter weights (`resume_adapter_file`) but not the step
count or optimizer state, so an interrupted mlx run starts its iterations
over from the saved adapter.

Not yet run on a Mac. Verify with
`uv run pytest -m slow` after setting `train.backend: mlx` in the smoke
config, and record the result.
