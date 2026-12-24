"""Copies of a file taken before a tool changes it, so any edit can be undone by hand."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

KEEP = 100  # newest snapshots kept per file


def snapshot(path: Path, history_dir: Path, reason: str = "", keep: int = KEEP) -> Path | None:
    """Copy `path` into `history_dir` and log why. Returns the copy, or None if no file yet."""
    if not path.exists():
        return None
    history_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
    copy = history_dir / f"{stamp}-{path.name}"
    copy.write_bytes(path.read_bytes())
    with (history_dir / "log.md").open("a") as log:
        log.write(f"- {stamp} {path.name}: {' '.join(reason.split()) or '(no reason)'}\n")

    old = sorted(history_dir.glob(f"*-{path.name}"))
    for p in old[:-keep]:
        p.unlink()
    return copy
