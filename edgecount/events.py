"""Event log (CSV + JSON lines, ISO-8601 timestamps) and hourly aggregation."""

from __future__ import annotations

import csv
import json
import threading
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

FIELDS = [
    "ts",
    "source",
    "frame",
    "video_s",
    "event",
    "name",
    "track_id",
    "direction",
    "dwell_s",
    "count_in",
    "count_out",
]


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds")


class EventLogger:
    """Thread-safe writer used by all source threads of one run."""

    def __init__(self, out_dir: str | Path, csv_enabled: bool = True, jsonl_enabled: bool = True):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._csv_fh = self._jsonl_fh = None
        self._csv = None
        if csv_enabled:
            self._csv_fh = (self.dir / "events.csv").open("w", newline="", encoding="utf-8")
            self._csv = csv.DictWriter(self._csv_fh, fieldnames=FIELDS)
            self._csv.writeheader()
        if jsonl_enabled:
            self._jsonl_fh = (self.dir / "events.jsonl").open("w", encoding="utf-8")

    def log(self, **record) -> dict:
        rec = {k: record.get(k, "") for k in FIELDS}
        if not rec["ts"]:
            rec["ts"] = now_iso()
        with self._lock:
            if self._csv is not None:
                self._csv.writerow(rec)
                self._csv_fh.flush()
            if self._jsonl_fh is not None:
                self._jsonl_fh.write(json.dumps({k: v for k, v in rec.items() if v != ""}) + "\n")
                self._jsonl_fh.flush()
        return rec

    def close(self) -> None:
        with self._lock:
            for fh in (self._csv_fh, self._jsonl_fh):
                if fh is not None:
                    fh.close()
            self._csv_fh = self._jsonl_fh = None
            self._csv = None


def read_jsonl(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.is_file():
        return []
    out = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue  # a partially written last line while the run is live
    return out


def hourly_counts(events: Iterable[dict]) -> list[dict]:
    """Aggregate crossing events into ``{hour, source, line, in, out}`` rows sorted by hour.

    ``hour`` is the local-time hour bucket of the ISO timestamp, e.g. ``2026-12-19T14:00``.
    """
    buckets: dict[tuple[str, str, str], dict[str, int]] = defaultdict(lambda: {"in": 0, "out": 0})
    for e in events:
        if e.get("event") != "cross" or e.get("direction") not in ("in", "out"):
            continue
        try:
            ts = datetime.fromisoformat(str(e["ts"]))
        except (KeyError, ValueError):
            continue
        hour = ts.replace(minute=0, second=0, microsecond=0).strftime("%Y-%m-%dT%H:00")
        buckets[(hour, str(e.get("source", "")), str(e.get("name", "")))][e["direction"]] += 1
    return [
        {"hour": h, "source": s, "line": ln, "in": v["in"], "out": v["out"]}
        for (h, s, ln), v in sorted(buckets.items())
    ]
