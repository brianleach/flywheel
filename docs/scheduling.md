# Night train, day serve

One box, two shifts. At night it stops serving, pulls in the day's traffic,
labels it, trains and gates a candidate. In the morning a human reads the
gate result and approves or not. By day it serves the champion and logs
traffic for the next night.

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

With `train.warm_start.min_new_rows` set, a model with too few new rows
skips training and costs only its collect and label time, so a quiet model
does not spend hours gating a candidate that a handful of rows cannot move.

## Training by day too

When there is no live traffic to serve, the day is idle GPU time. A second
timer runs the same `flywheel night` list in a day window:

`flywheel-day.service`:

```ini
[Service]
Type=oneshot
# The night run can overrun the window's start; two runs would share the GPU.
ExecCondition=/bin/sh -c '! systemctl --user is-active -q flywheel-night.service'
# The window's end: the stop's SIGTERM records the stage's end, and the next
# window resumes from the last checkpoint.
TimeoutStartSec=8h
WorkingDirectory=%h/code/flywheel
EnvironmentFile=%h/.config/flywheel/serve.env
ExecStartPre=/usr/bin/systemctl --user stop flywheel-serve.service
ExecStart=%h/code/flywheel/.venv/bin/flywheel night -c configs/a.yaml -c configs/b.yaml
ExecStopPost=/usr/bin/systemctl --user start flywheel-serve.service
```

`flywheel-day.timer` is the night timer with `OnCalendar=*-*-* 09:00`. A
model with fewer than `min_new_rows` new rows trains nothing, so serving is
back within minutes on most days; the window matters for a first cycle or a
run that needs more than a night. Serving is down while a day run trains, so
anything calling the model must fail quietly.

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

## Watching it pay off

`flywheel scoreboard -c configs/<model>.yaml` prints month-to-date train,
serve and idle hours, rental-equivalent dollars (busy hours at
`scoreboard.hourly_rate`, default $0.76), displaced inference spend (tokens
served at `scoreboard.price_per_million_tokens`), and all-time value against
`scoreboard.hardware_cost` (default $6,950).
