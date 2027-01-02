# Night train, day serve

One box, two shifts. At night it stops serving, pulls in the day's traffic,
labels it, trains and gates a candidate. In the morning a human reads the
gate result and approves or not. By day it serves the champion and logs
traffic for the next night, and drains the same config list during quiet
stretches.

```
22:00  flywheel stop     --config configs/<model>.yaml
22:01  flywheel run      --config configs/<model>.yaml --stage all
07:30  (human)  read runs/<model>/gate/<run>-vs-<champion>-*.md, then flywheel promote <run> --approve
08:00  flywheel run      --config configs/<model>.yaml --stage serve --for 50400
```

`--stage all` runs collect, label, train and gate, then a serve check that
starts the champion, answers one probe through the proxy and stops. It never
promotes: the gate only marks a better run `pending_approval`.

`--stage serve --for 50400` serves for 14 hours and exits, so the night job
always finds the GPU free. `flywheel stop` is the backstop.

## Guards that make the schedule safe

- Train refuses to start while any flywheel model server is up, or while
  ollama has a model loaded. Set `labeler.teacher.unload_ollama: true` so
  the label stage unloads its teacher when it is done.
- Train, the gate and `rl-signal` refuse to start while any other program
  holds GPU memory, and name it. The ROCm driver or `nvidia-smi` says which;
  the mlx backend does not check. A program that uses the GPU only through
  Vulkan is not seen.
- Serve refuses to start while a training run is in progress, so a long
  night run that overruns 08:00 keeps the GPU; serve starts the next day.
- Every stage is idempotent: a night with no new traffic trains nothing, and
  a run interrupted by a hang or a reboot resumes from its last checkpoint
  when the same command runs again.

## More than one model a night

`flywheel night -c a.yaml -c b.yaml` runs every stage for each config in
order, so the models take turns on the GPU. Each one's `train.max_hours`
caps its share of the night. A model that fails is reported and the next
one still runs; the exit code is non-zero if any failed. Put the model
whose traffic matters most first.

Add `--capture` to keep logging requests while the models train: a log-only
proxy holds every config's serve port, as in a daytime drain, and steps aside
for each model's closing serve check. Stop the model servers first.

With `train.warm_start.min_new_rows` set, a model with too few new rows
skips training and costs only its collect and label time, so a quiet model
does not spend hours gating a candidate that a handful of rows cannot move.
Rows count from the champion, and again from the last finished run started
from it, so a rejected candidate is not followed by another on nearly the same
data. Changing the recipe, such as the learning rate, skips that second wait.

After `gate.max_rejections` rejections in a row (3 unless set) by the same
champion with the same recipe, training pauses, however much data arrives. The
log and the jobs page say so. A new recipe, a new champion or a higher limit
starts it again.

## A config outside the flywheel checkout

Install the command once so a timer does not need the checkout as its working
directory:

```bash
uv tool install --editable ~/code/flywheel
```

That puts `flywheel` on `PATH` (`~/.local/bin/flywheel`) and tracks the
checkout, so new commits take effect without reinstalling.

Config paths resolve against the folder above the config's directory, not the
process working directory. A config at `~/code/other/configs/model.yaml` has
`~/code/other` as its base, and `root: data` puts its data, runs and artifacts
under `~/code/other/data`. To write a starter in another project without
leaving your current directory:

```bash
flywheel init model --dir ~/code/other
```

Run it once from any folder with an absolute config path:

```bash
flywheel run -c ~/code/other/configs/model.yaml --stage all
```

Add the config by absolute path to the same `flywheel night` list instead of
giving it its own timer:

```ini
ExecStart=%h/.local/bin/flywheel night \
  -c %h/code/flywheel/configs/a.yaml \
  -c %h/code/other/configs/b.yaml
```

`WorkingDirectory` is not needed. Put jobs from different roots in this one
list: the GPU preflight only sees pidfiles under a config's own `root`, so two
timers for different roots would not see each other and could train on the GPU
at once. The list runs them one at a time.

systemd does not read shell exports. Set `train.python` in the config, or add
`Environment=FLYWHEEL_PYTHON=...` to the unit; `serve.env` carries only the
serve key.

## Draining during the day

The night timer is the full drain window. During the day, serving has
priority, but the GPU can drain the same config list whenever served traffic
has been quiet for `--quiet-minutes` (default 15). Probes do not count as
traffic; shadow requests do.

The proxy and traffic logs are CPU-only, so a log-only proxy runs on the
serve ports while training uses the GPU:

- `flywheel capture -c a.yaml -c b.yaml` listens on each config's serve port
  and logs non-probe requests to the traffic files without loading a model.
  Shadow requests get 202; live requests get 503 so the site falls back.
- `flywheel drain -c a.yaml -c b.yaml` checks the quiet window, then runs
  collect, label, train and gate per config. If real traffic appears while it
  runs, it stops before the next stage or config, leaving the rest for the
  next idle window. It skips the serve check; serving comes back after.

`flywheel-capture.service`:

```ini
[Unit]
Description=flywheel: log-only proxy during a daytime drain

[Service]
Type=simple
ExecStart=%h/.local/bin/flywheel capture -c %h/code/flywheel/configs/a.yaml -c %h/code/other/configs/b.yaml
```

`flywheel-drain.service`:

```ini
[Unit]
Description=flywheel: drain training during quiet daytime traffic

[Service]
Type=oneshot
# The night run can overrun the day; two runs would share the GPU.
ExecCondition=/bin/sh -c '! systemctl --user is-active -q flywheel-night.service'
# Keep serving up unless traffic has been quiet.
ExecCondition=%h/.local/bin/flywheel drain --check -c %h/code/flywheel/configs/a.yaml -c %h/code/other/configs/b.yaml --quiet-minutes 15
# Bound a single drain; SIGTERM records the stage's end and the next idle
# window resumes from the last checkpoint.
TimeoutStartSec=8h
# List any other serve units too.
ExecStartPre=/usr/bin/systemctl --user stop flywheel-serve.service
ExecStartPre=/usr/bin/systemctl --user start flywheel-capture.service
ExecStart=%h/.local/bin/flywheel drain -c %h/code/flywheel/configs/a.yaml -c %h/code/other/configs/b.yaml --quiet-minutes 15
ExecStopPost=/usr/bin/systemctl --user stop flywheel-capture.service
ExecStopPost=/usr/bin/systemctl --user start flywheel-serve.service
```

`flywheel-drain.timer` checks every 15 minutes from 08:00 to 21:45:

```ini
[Timer]
OnCalendar=*-*-* 08..21:00/15
Persistent=false

[Install]
WantedBy=timers.target
```

A model with fewer than `min_new_rows` new rows since its champion, or since
the last run from that champion, trains nothing, so most day ticks return
quickly. The capture proxy keeps logging requests while a
drain runs, so traffic is not lost just because the model server is stopped.
Enable with `systemctl --user enable --now flywheel-drain.timer`.

## Training more than one night

A run that needs more than a night, such as a full Insert Coin epoch on
Qwen3-8B, should get its own window: skip the day serve and let the night
job resume each evening. The checkpoint cadence (`save_steps`) bounds what
a stop costs.

## cron (Linux)

```cron
SHELL=/bin/bash
PATH=/home/you/.local/bin:/usr/local/bin:/usr/bin:/bin
0 22 * * *  cd ~/code/flywheel && uv run flywheel stop -c configs/insert-coin.yaml; uv run flywheel run -c configs/insert-coin.yaml --stage all >> runs/insert-coin/night.log 2>&1
0 8 * * *   cd ~/code/flywheel && uv run flywheel run -c configs/insert-coin.yaml --stage serve --for 50400 >> runs/insert-coin/day.log 2>&1
```

## systemd user timers (Linux)

`~/.config/systemd/user/flywheel-night.service`:

```ini
[Unit]
Description=flywheel night train

[Service]
Type=oneshot
WorkingDirectory=%h/code/flywheel
ExecStartPre=-%h/.local/bin/uv run flywheel stop -c configs/insert-coin.yaml
ExecStart=%h/.local/bin/uv run flywheel run -c configs/insert-coin.yaml --stage all
```

`flywheel-night.timer`:

```ini
[Timer]
OnCalendar=*-*-* 22:00
Persistent=true

[Install]
WantedBy=timers.target
```

The day unit is the same with `--stage serve --for 50400` and
`OnCalendar=*-*-* 08:00`. Enable with
`systemctl --user enable --now flywheel-night.timer flywheel-day.timer`.

### Serving as a service, paused for the night

When the served model is a live target (Insert Coin's shadow mode reaches
it through a tunnel), serve as a long-running unit that starts at boot,
and have the night job stop it before training and start it after. This
replaces the day timer. With lingering on (`loginctl enable-linger`),
user units start at boot without a login.

`flywheel-serve.service`:

```ini
[Unit]
Description=flywheel serve
After=network-online.target

[Service]
WorkingDirectory=%h/code/flywheel
EnvironmentFile=%h/.config/flywheel/serve.env
ExecStart=%h/code/flywheel/.venv/bin/flywheel run -c configs/insert-coin.yaml --stage serve
Restart=on-failure
RestartSec=60

[Install]
WantedBy=default.target
```

`serve.env` (mode 600) holds the variable `serve.api_key_env` names. A
clean stop exits 0 and stays stopped; a crash, or ollama not up yet at
boot, retries after a minute.

`flywheel-night.service`:

```ini
[Service]
Type=oneshot
TimeoutStartSec=infinity
WorkingDirectory=%h/code/flywheel
ExecStartPre=/usr/bin/systemctl --user stop flywheel-serve.service
ExecStart=%h/code/flywheel/.venv/bin/flywheel run -c configs/insert-coin.yaml --stage all
ExecStopPost=/usr/bin/systemctl --user start flywheel-serve.service
```

`ExecStopPost` runs whether the night succeeded or failed, so serving
always comes back. Use the timer above with `Persistent=false`: a missed
night should not start training at an hour nobody chose. After
`flywheel promote <run> --approve`, run
`systemctl --user restart flywheel-serve` to serve the new champion.

## launchd (macOS)

`~/Library/LaunchAgents/com.flywheel.night.plist`:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>com.flywheel.night</string>
  <key>WorkingDirectory</key><string>/Users/you/code/flywheel</string>
  <key>ProgramArguments</key>
  <array>
    <string>/bin/zsh</string><string>-lc</string>
    <string>uv run flywheel stop -c configs/insert-coin.yaml; uv run flywheel run -c configs/insert-coin.yaml --stage all</string>
  </array>
  <key>StartCalendarInterval</key><dict><key>Hour</key><integer>22</integer><key>Minute</key><integer>0</integer></dict>
  <key>StandardOutPath</key><string>/Users/you/code/flywheel/runs/night.log</string>
  <key>StandardErrorPath</key><string>/Users/you/code/flywheel/runs/night.log</string>
</dict>
</plist>
```

Load with `launchctl load ~/Library/LaunchAgents/com.flywheel.night.plist`.
The day agent is the same with the serve command and `Hour` 8.

## An orchestrator

Anything that can run a command on a schedule can drive flywheel: each stage
is a separate `flywheel run --stage <name>` call that exits non-zero on
failure, and `flywheel status` and `flywheel scoreboard` print plain text. An
orchestrator can run the stages one by one to retry or alert per stage.

## Watching the jobs

`flywheel ui -c configs/a.yaml -c configs/b.yaml` serves a read-only page at
`http://127.0.0.1:8700/` (`--port` changes it). On Linux, name the timers that
run these configs with `--timer` and the page shows when they next start.

It is cheap enough to leave open during training. A refresh, every 5 seconds
while the page is visible, runs `ps` once and a few small queries per model.
It reads at most the last 64 KB of the current `train.log`, only when that
file changed, and only the lines added to the traffic files since the last
refresh. The timers are asked for once a minute.

Time left is worked out from the steps the page has seen finish in this run
and the run's last checkpoint, so it says "estimating" for the first few
steps. Only training records its steps; the other stages show how long they
have been running.

To keep it running, an optional `flywheel-ui.service`:

```ini
[Unit]
Description=flywheel: read-only jobs page

[Service]
ExecStart=%h/.local/bin/flywheel ui -c %h/code/flywheel/configs/a.yaml -c %h/code/other/configs/b.yaml --timer flywheel-night
Nice=15
Restart=on-failure
# SIGTERM exits 143.
SuccessExitStatus=143

[Install]
WantedBy=default.target
```

From another machine, forward the port over ssh with the same number on both
ends (`ssh -L 8700:127.0.0.1:8700 <box>`): the page refuses any other host
name or port.

### On a public name

`--public-host flywheel.example.com --token-env FLYWHEEL_UI_TOKEN` lets a
tunnel serve the page. `/` becomes a short public page about flywheel, and the
jobs move to `/jobs` behind a login that takes the token. It does not start
unless that variable holds at least 32 characters. The server still binds to
127.0.0.1, and reaching it by a loopback name needs the token too.

```bash
(umask 077 && echo "FLYWHEEL_UI_TOKEN=$(openssl rand -hex 24)" > ~/.config/flywheel/ui.env)
```

Add `EnvironmentFile=%h/.config/flywheel/ui.env` and the two options to the
unit. A login lasts 30 days; a new token ends every session. Five wrong tokens
from one address pause it for ten minutes.

A Cloudflare tunnel can share the name with a serve proxy that has
`serve.api_key_env` set. The first rule that matches wins:

```yaml
ingress:
  - hostname: flywheel.example.com
    path: ^/v1/
    service: http://127.0.0.1:8200
  - hostname: flywheel.example.com
    service: http://127.0.0.1:8700
  - service: http_status:404
```

## Watching it pay off

`flywheel scoreboard -c configs/<model>.yaml` prints month-to-date train,
serve and idle hours, rental-equivalent dollars (busy hours at
`scoreboard.hourly_rate`, default $0.76), displaced inference spend (tokens
served at `scoreboard.price_per_million_tokens`), and all-time value against
`scoreboard.hardware_cost` (default $6,950).
