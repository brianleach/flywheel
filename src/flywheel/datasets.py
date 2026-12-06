"""Versioned, content-hashed datasets.

A dataset is data/<model>/datasets/<kind>/<hash>/rows.jsonl plus a
manifest.json. The hash covers the rows only, sorted, so the same rows
always give the same version, whatever order a source produced them in.
Writing a version that exists is a no-op: that is what makes collect and
label idempotent.
"""

import hashlib
import json
import time
from collections.abc import Iterable, Iterator
from pathlib import Path


def canonical(row: dict) -> str:
    return json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def read_jsonl(path: Path) -> Iterator[dict]:
    with open(path) as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f"{path}:{n}: not JSON ({e})") from e


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    n = 0
    with open(tmp, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    tmp.replace(path)
    return n


def content_hash(rows: list[dict]) -> str:
    h = hashlib.sha256()
    for line in sorted(canonical(r) for r in rows):
        h.update(line.encode())
        h.update(b"\n")
    return h.hexdigest()[:16]


def save_version(base: Path, kind: str, rows: list[dict], manifest: dict) -> tuple[str, Path, bool]:
    """Write rows as a new version. Returns (hash, dir, created)."""
    rows = sorted(rows, key=canonical)
    digest = content_hash(rows)
    out = base / "datasets" / kind / digest
    if (out / "manifest.json").exists():
        return digest, out, False
    write_jsonl(out / "rows.jsonl", rows)
    manifest = {"hash": digest, "kind": kind, "rows": len(rows), "created": time.time(), **manifest}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    return digest, out, True


def load_version(path: Path) -> list[dict]:
    return list(read_jsonl(Path(path) / "rows.jsonl"))


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
