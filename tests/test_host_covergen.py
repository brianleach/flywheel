"""The systemd timer reader: a real listing, and output that is not JSON."""

import subprocess

from flywheel.ui import host


def test_read_reports_the_next_start_and_command_of_a_listed_timer(monkeypatch):
    monkeypatch.setattr(host.shutil, "which", lambda cmd: f"/usr/bin/{cmd}")

    def fake_run(command, **kwargs):
        if "list-timers" in command:
            out = '[{"unit": "m.timer", "next": 2000000000, "activates": "m.service"}]'
        else:
            out = "ExecStart={ path=/usr/bin/flywheel ; argv[]=/usr/bin/flywheel night }\n"
        return subprocess.CompletedProcess(command, 0, out, "")

    monkeypatch.setattr(host.subprocess, "run", fake_run)

    timers = host.Timers(["m.timer"])

    assert timers.read(1000.0) == [
        host.Timer(
            "m", 2000.0, "ExecStart={ path=/usr/bin/flywheel ; argv[]=/usr/bin/flywheel night }\n"
        )
    ]


def test_read_returns_no_timers_when_systemctl_output_is_not_json(monkeypatch):
    monkeypatch.setattr(host.shutil, "which", lambda cmd: f"/usr/bin/{cmd}")

    def fake_run(command, **kwargs):
        return subprocess.CompletedProcess(command, 0, "Failed to list timers.\n", "")

    monkeypatch.setattr(host.subprocess, "run", fake_run)

    timers = host.Timers(["m.timer"])

    assert timers.read(1000.0) == []
