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
- **Claude's answer as a label:** collect would read it from the site,
  through the proxy log (the site sends it as a field) or a source that
  reads insert-coin's messages table. Either is a new remote data path, so
  it needs a `data_policy` decision: Insert Coin's traffic is not
  local-only once it comes from a hosted site.
- **insert-coin:** a fire-and-forget call after `onFinish`, behind an env
  flag, with a short timeout. One change in the chat route.
- **Privacy:** users' questions start going to the box. The site's privacy
  terms should cover it before it ships.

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

## Decisions for the owner

1. Start step 1 (export the champion to GGUF and run the Claude
   comparison)?
2. Shadow mode: the tunnel, the access token, Insert Coin traffic leaving
   `local-only`, and the privacy terms.
3. Whether the local model should learn tool use, or answer without tools.
