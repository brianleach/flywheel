"""Recent served-traffic checks for the daytime drain."""

import time
from collections.abc import Iterable

from flywheel.config import Config
from flywheel.datasets import read_jsonl
from flywheel.sources import traffic_dir


def traffic_recent(
    configs: Iterable[Config], quiet_seconds: float, now: float | None = None
) -> bool:
    """True when any config logged a non-probe request within the quiet window."""
    now = time.time() if now is None else now
    cutoff = now - quiet_seconds
    for config in configs:
        for path in traffic_dir(config).glob("*.jsonl"):
            try:
                if path.stat().st_mtime < cutoff:
                    continue
            except OSError:
                continue
            for record in read_jsonl(path):
                if record.get("probe"):
                    continue
                ts = record.get("ts")
                if not isinstance(ts, (int, float)) or ts >= cutoff:
                    return True
    return False
