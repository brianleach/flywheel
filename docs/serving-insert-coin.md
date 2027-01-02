# Serving a flywheel model to a live site

Insert Coin, a pinball and arcade repair assistant, is the worked case. Its
site answers with a hosted model. This is how a flywheel model can answer for
a site like that, in steps that each stand on their own.

## What to settle before hosting

| Question | What is needed |
|---|---|
| Quality against the hosted model | The same eval run on both, champion and hosted model |
| Tools | Serve without tools (retrieval in the prompt only), or train on tool traces |
| Streaming | A server that streams: the builtin torch server refuses `stream: true`; `serve.engine: ollama` does stream |
| Speed | A quantized model in ollama: the builtin server took about 80 s an answer at 768 tokens in the gate |
| Reachability | Model servers bind to 127.0.0.1, so an outbound tunnel to the proxy, or a rented host |

Tools and quality decide whether the model can answer at all; the rest is
plumbing.

## Step 1: measure against the hosted model

Ask the champion and the hosted model the same questions, with the same
retrieved context, and score both the same way. This needs no hosting.

**Decides:** whether to go on, and for which kinds of question.

## Step 2: shadow mode

The site keeps answering with its hosted model. After each turn it also sends
the same system prompt and messages, without tools, to the flywheel model, and
does not wait for or show the answer.

- **No user risk.** Nobody sees the shadow answer, so the box being down, slow
  or wrong costs nothing.
- **It brings real traffic:** real questions with the real prompt.
- **Every shadow row comes with the hosted model's answer.** That is a label
  for training and a reference for the traffic eval, in place of a local
  teacher's guess. Check that the hosted model's terms allow training on its
  answers.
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
  in the Modelfile (read in ollama 0.35.0, 0.35.1 and 0.40.25).
  `serve.ollama.fill_sampling: true` makes the proxy add the configured values
  to such requests and log them. It is off by default because it changes live
  answers.
- **The proxy**: a request with `X-Flywheel-Shadow: 1` is answered 202 at
  once and generated afterwards, one at a time, then logged with
  `"shadow": true`. The site never waits on the box, and the tunnel's
  100-second limit never applies. More than `serve.shadow_queue` (100)
  waiting are refused with 429. When the copy ends with the site's answer,
  the proxy drops that turn before asking the model and logs the request
  whole; collect then keeps the answer as the row's label (labeler
  `site`), so the teacher is not asked. The answer arrives on the same
  inbound request as the question, so flywheel makes no new outbound call and
  `data_policy` is unchanged.
- **The tunnel**: a hostname such as `flywheel.example.com` is a CNAME to the
  box's Cloudflare tunnel; its ingress rule points at the proxy on
  127.0.0.1:8200.
- **The site**: once the response has gone, it posts the system prompt, the
  message text and the finished answer, with no user id. Keep the call behind
  a setting, with a short timeout.

## Step 3: answer a slice for real, with fallback

Once shadow data shows the champion matching the hosted model on some kind of
question, route that slice to it: a flag per request, the hosted model as the
fallback on any error or timeout, and users' feedback logged. Uptime now
matters, so the choice is:

- **The box through the tunnel.** No marginal cost. One box on a home
  connection is fine for a slice with fallback, not for all traffic.
- **A rented host with scale-to-zero.** Pays per active hour, and traffic logs
  have to come back to the box for collect.

## A Cloudflare tunnel to the box

The cheapest reachable host is the box itself. `cloudflared` on the box
dials out to Cloudflare and maps a hostname on a Cloudflare zone (say
`flywheel.example.com`) to the flywheel proxy on 127.0.0.1, so nothing
listens on a public port and the model server keeps its loopback bind.

- **Access:** a Cloudflare Access service token on the hostname can refuse
  requests at Cloudflare's edge, before they reach the box. The site sends
  `CF-Access-Client-Id` and `CF-Access-Client-Secret`.
- **Logging comes free:** requests land on the flywheel proxy, so traffic
  is logged where collect reads it, and `local-only` can hold for the
  model's side (the question still comes from a hosted site).
- **Timeouts:** Cloudflare drops a response that sends nothing for 100
  seconds. A streamed answer is fine; the builtin server's 80-second,
  non-streamed answers are too close.
- **The night shift:** the box stops serving while it trains, so the
  hostname answers with an error at night. Fine in shadow mode; a live
  slice needs the site to fall back.
- **Cost:** nothing beyond the box's power.
