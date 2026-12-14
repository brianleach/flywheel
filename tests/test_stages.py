import os
import signal

import pytest

from flywheel.stages import exit_on_sigterm, recorded


def test_a_sigterm_records_the_stage_as_ended(ctx):
    previous = signal.getsignal(signal.SIGTERM)

    @recorded("train")
    def stopped(ctx):
        os.kill(os.getpid(), signal.SIGTERM)

    try:
        exit_on_sigterm()
        with pytest.raises(SystemExit):
            stopped(ctx)
    finally:
        signal.signal(signal.SIGTERM, previous)
    row = ctx.registry.query("SELECT status, ended FROM stage_runs")[-1]
    assert row["status"] == "failed" and row["ended"] is not None
