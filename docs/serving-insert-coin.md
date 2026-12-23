# Serving the Insert Coin model to the real site

The Insert Coin site answers with Claude today. This is how the flywheel
model could answer for it, in steps that each stand on their own, and what
has to be true before each one.

Researched 2026-12-10 against insert-coin at 2fcf444. insert-coin's own
docs/hosting.md (2026-04-24) compares rented hosts for a Llama 3 8B merge;
its prices predate the move to Qwen3-8B and need a fresh check.

## What the site does today

`apps/web/app/api/chat/route.ts`, per chat turn:

1. Retrieves up to 6 manual chunks for the question (5 s timeout) and
   builds a system prompt with the machine context and those chunks.
2. Streams an answer from Claude Sonnet 5.5 with adaptive thinking, up to
   8,192 output tokens.
3. Offers five tools (lookupPart, searchManual, getMachineInfo,
   findSimilarIssues, logResolution) and allows up to 5 steps.
4. Saves the answer and counts tokens against the user's cap.

## The gaps, before hosting matters

| Gap | Today | Needed |
|---|---|---|
| Quality against Claude | Measured only against the base Qwen3-8B (token F1 0.60 vs 0.43 on usenet threads) | The same Insert Coin eval run on both, champion and Claude |
| Tools | The fine-tune never saw a tool call; insert-coin's eval cells offer none | Serve without tools (retrieval in the prompt only), or train on tool traces |
| Streaming | flywheel's builtin torch server refuses `stream: true` | A server that streams: llama.cpp or ollama with a GGUF, or vLLM |
| Speed | The builtin server took about 80 s an answer at 768 tokens in the gate | llama.cpp or ollama on a quantized merge; measure tokens per second on the Framework |
| Reachability | Model servers bind to 127.0.0.1; the site runs on Vercel | An outbound tunnel to the proxy, or a rented host |

Tools and quality decide whether the model can answer at all; the rest is
plumbing.

## Step 1: measure against Claude (no hosting)

Run insert-coin's eval harness (`evals/run.ts`, which already has an
`ollama` answer provider and a no-tools mode) on the flywheel champion and
on Claude, same questions, same retrieved chunks. That needs the champion
as a GGUF in ollama: merge the adapter into Qwen3-8B, convert, quantize.
flywheel has no export step yet; this is where it would go.

**Decides:** whether to go on, and for which kinds of question.

## Step 2: shadow mode (the recommended next move)

The site keeps answering with Claude. After each turn it also sends the
same system prompt and messages, without tools, to the flywheel model, and
does not wait for or show the answer.

Why this first:

- **No user risk.** Nobody sees the shadow answer, so the box being down,
  slow or wrong costs nothing. That makes the Framework good enough to host
  it today.
- **It is the traffic milestone 4 is waiting for.** Real Insert Coin
  questions with the real prompt, instead of the one off-topic question
  logged so far.
- **Every shadow row comes with Claude's answer.** That is a strong label
  for training and a reference for the traffic eval, in place of a local
  teacher's guess.

What it takes:

- **flywheel:** a streaming-capable, faster serve engine (above), and the
  proxy reachable from Vercel. A tunnel (Cloudflare Tunnel or Tailscale
  Funnel) dials out from the box to the proxy on 127.0.0.1, so the server
  still binds to loopback; the tunnel needs an access token so only the
  site can call it. This is an architecture change to flywheel and to its
  127.0.0.1 rule's spirit, so it needs a yes first.
- **Claude's answer as a label:** the site sends it as the copy's last
  message. It arrives on the same inbound request as the question, so
  flywheel makes no new outbound call and `data_policy` is unchanged.
- **insert-coin:** a fire-and-forget call after `onFinish`, behind an env
  flag, with a short timeout. One change in the chat route.
- **Privacy:** users' questions start going to the box. The site's privacy
  terms should cover it before it ships.

### How shadow mode is wired

- **flywheel** (`configs/insert-coin.yaml`): `serve.engine: ollama` merges
  the champion, converts it to a Q4_K_M GGUF with llama.cpp and serves it
  through the local ollama, which streams and is much faster than the
  builtin server. `serve.api_key_env: FLYWHEEL_SERVE_KEY` makes the proxy
  refuse requests without that bearer token.
- **Sampling**: ollama's OpenAI endpoint uses temperature 1.0 and top_p 1.0
  for a request that leaves them out, whatever `serve.ollama.parameters` puts
  in the Modelfile (read in ollama 0.35.0, 0.35.1 and 0.40.25). The site's
  shadow copies leave both out. `serve.ollama.fill_sampling: true` makes the
  proxy add the configured values to such requests and log them. It is off
  by default because it changes live answers.
- **The proxy**: a request with `X-Flywheel-Shadow: 1` is answered 202 at
  once and generated afterwards, one at a time, then logged with
  `"shadow": true`. The site never waits on the box, and the tunnel's
  100-second limit never applies. More than `serve.shadow_queue` (100)
  waiting are refused with 429. When the copy ends with the site's answer,
  the proxy drops that turn before asking the model and logs the request
  whole; collect then keeps the answer as the row's label (labeler
  `site`), so the teacher is not asked.
- **The tunnel**: a hostname such as `flywheel.example.com` is a CNAME to the box's
  existing Cloudflare tunnel; its ingress rule points at the proxy on
  127.0.0.1:8200.
- **Insert Coin**: `apps/web/lib/shadow.ts` posts the system prompt, the
  message text and Claude's finished answer (no user id) from the chat
  route in `after()`, once the response has gone. Off unless `FLYWHEEL_SHADOW_URL` and
  `FLYWHEEL_SHADOW_KEY` are set in Vercel.

## Step 3: answer a slice for real, with fallback

Once shadow data shows the champion matching Claude on some kind of
question, route that slice to it: a flag per request, Claude as the
fallback on any error or timeout, and the user's thumbs (if the site adds
them) logged as feedback. Uptime now matters, so the choice is:

- **The Framework through the tunnel.** No marginal cost, and it is the
  flywheel's day shift. One box on a home connection: fine for a slice with
  fallback, not for all traffic.
- **A rented host with scale-to-zero** (insert-coin's docs/hosting.md menu:
  Hugging Face Inference Endpoints, RunPod Serverless, Modal). Pays per
  active hour, and traffic logs have to come back to the box for collect.
  Re-price for Qwen3-8B before choosing.
- **The DGX Spark** once it arrives, with vLLM for throughput.

## A Cloudflare tunnel to the box

The cheapest reachable host is the box itself. `cloudflared` on the box
dials out to Cloudflare and maps a hostname on a Cloudflare zone (say
`flywheel.example.dev`) to the flywheel proxy on 127.0.0.1, so nothing
listens on a public port and the model server keeps its loopback bind.

- **Access:** a Cloudflare Access service token on the hostname. The site
  sends `CF-Access-Client-Id` and `CF-Access-Client-Secret`; anything
  without them is refused at Cloudflare's edge, before it reaches the box.
- **Logging comes free:** requests land on the flywheel proxy, so traffic
  is logged where collect reads it, and `local-only` can hold for the
  model's side (the question still comes from a hosted site).
- **Timeouts:** Cloudflare drops a response that sends nothing for 100
  seconds. A streamed answer is fine; the builtin server's 80-second,
  non-streamed answers are too close. A streaming engine (llama.cpp or
  ollama on a GGUF) comes first.
- **The night shift:** the box stops serving while it trains, so the
  hostname answers with an error at night. Fine in shadow mode; a live
  slice needs the site to fall back to Claude.
- **Cost:** nothing beyond the box's power.

## Fireworks (checked 2026-12-10)

From docs.fireworks.ai and fireworks.ai/pricing on 2026-12-10.

**The current model (a Qwen3-8B LoRA) is not cheap there.** LoRA adapters
are served per token ("Specialized Model Inference") only on three base
models: GLM 5.3 Flash, Kimi K3 and Muse Glimmer 30B. A Qwen3-8B adapter
needs an On Demand deployment: $8 an H100-hour billed by the second, no
charge for start-up, scaling to zero after an idle window (1 hour by
default, 5 minutes at least). Kept warm 10 hours a day that is about $2,400
a month; scaled to zero, every cold chat waits for the model to load.

**Per-token serving needs a different base model:**

| Base | Size | Per 1M tokens (in / out) | One Insert Coin turn (8k in, 2k out) | Train it here? |
|---|---|---|---|---|
| GLM 5.3 Flash | 320B MoE, 18B active, MIT | $0.15 / $0.50 | about $0.002 | No: the weights do not fit in 128 GB |
| Muse Glimmer 30B | 29.7B dense, Apache 2.0, built for tool calling | $0.35 / $1.50 | about $0.006 | Yes, slowly: about 60 GB of bf16 weights; expect several times the 159 s a step of Qwen3-8B |
| Kimi K3 | large | $3.00 / $15.00 | about $0.05 | No |

Limits: adapters are imported as a PEFT folder (adapter_config.json plus
adapter_model.safetensors, rank 4 to 64), which is what flywheel's torch
backend writes; loading takes under 5 minutes; 3 adapters per base model
at a time, enough for a champion and a candidate.

**The shape that fits flywheel: train at home, serve on Fireworks.**
flywheel trains a Muse Glimmer 30B LoRA at night on the box, the gate and
the human approve it, and promote uploads the adapter and loads it on
Fireworks serverless. The site calls Fireworks' OpenAI-compatible endpoint
per token, with no box exposed to the internet and no tunnel. Traffic logs
have to come back from the site for collect, so Insert Coin runs as
`allow-remote`. Muse Glimmer's tool calling could also close the tools gap,
since the site's five tools could be part of the training data.

What it would take: a Muse Glimmer config and a first local cycle to
measure step time and memory (the Spark helps here), a promote hook that
runs `firectl model create` and `firectl model load-lora --serverless`,
and the step 1 comparison against Claude run on the Fireworks endpoint.

## Decisions for the owner

1. Start step 1 (export the champion to GGUF and run the Claude
   comparison)?
2. Shadow mode: the tunnel, the access token, Insert Coin traffic leaving
   `local-only`, and the privacy terms.
3. Whether the local model should learn tool use, or answer without tools.
