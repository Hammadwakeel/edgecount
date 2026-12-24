"""Summarise a soak run (scripts/soak/soak.sh): memory trend, FPS per camera, reconnects and recovery after outages.

Usage: python scripts/soak/soak_summary.py results/raw/soak/TAG [--outages 900:60:pause 1800:0:restart ...]
Outage spec = start_s:duration_s:label (seconds since the soak started). Writes TAG/summary.json and prints it.
"""

import argparse
import json
import statistics
from pathlib import Path


def mem_mb(s: str) -> float:
    s = s.strip()
    for unit, f in (("GiB", 1024.0), ("MiB", 1.0), ("KiB", 1 / 1024)):
        if s.endswith(unit):
            return float(s[: -len(unit)]) * f
    return float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--outages", nargs="*", default=[])
    a = ap.parse_args()
    run = Path(a.run)
    rows = []
    for line in (run / "samples.jsonl").read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(r.get("state"), dict) and r["state"].get("cameras"):
            rows.append(r)
    outages = []
    for o in a.outages:
        s, d, label = o.split(":", 2)
        outages.append((float(s), float(d), label))

    cams = [c["name"] for c in rows[0]["state"]["cameras"]]
    mem = [(r["t"], mem_mb(r.get("container_mem", ""))) for r in rows]
    rss = [(r["t"], r["state"].get("rss_mb")) for r in rows]
    third = max(1, len(rows) // 3)

    def mean(v):
        v = [x for x in v if x is not None]
        return round(statistics.fmean(v), 1) if v else None

    out = {
        "samples": len(rows),
        "duration_s": rows[-1]["t"],
        "status_counts": {},
        "container_mem_mb": {
            "first": round(mem[0][1], 1),
            "max": round(max(m for _, m in mem), 1),
            "last": round(mem[-1][1], 1),
            "mean_first_third": mean([m for _, m in mem[:third]]),
            "mean_last_third": mean([m for _, m in mem[-third:]]),
        },
        "rss_mb": {
            "first": rss[0][1],
            "max": max(x for _, x in rss if x is not None),
            "last": rss[-1][1],
            "mean_first_third": mean([x for _, x in rss[:third]]),
            "mean_last_third": mean([x for _, x in rss[-third:]]),
        },
        "cameras": {},
        "outages": [],
    }
    for r in rows:
        st = r["state"]["status"]
        out["status_counts"][st] = out["status_counts"].get(st, 0) + 1

    def in_outage(t):
        return any(s <= t <= s + d + 60 for s, d, _ in outages)

    for name in cams:
        cs = [(r["t"], next(c for c in r["state"]["cameras"] if c["name"] == name)) for r in rows]
        fps_ok = [c["fps"] for t, c in cs if not in_outage(t) and t > 60]
        last = cs[-1][1]
        out["cameras"][name] = {
            "mode": last["mode"],
            "fps_mean_outside_outages": mean(fps_ok),
            "fps_min_outside_outages": round(min(fps_ok), 2) if fps_ok else None,
            "fps_avg_reported_end": last.get("fps_avg"),
            "frames": last["frames"],
            "reconnects": last["source"]["reconnects"],
            "unhealthy_samples": sum(1 for _, c in cs if not c["healthy"]),
            "latency_ms_p50_end": last["latency_ms_p50"],
            "latency_ms_p95_end": last["latency_ms_p95"],
            "counts_end": last["counts"],
        }
    for s, d, label in outages:
        o = {"label": label, "start_s": s, "duration_s": d, "recovered_s": {}}
        for name in cams:
            cs = [(r["t"], next(c for c in r["state"]["cameras"] if c["name"] == name)) for r in rows]
            down = [t for t, c in cs if s <= t <= s + d + 300 and not c["healthy"]]
            back = [t for t, c in cs if t > max(down + [s + d]) and c["healthy"]] if down else []
            o["recovered_s"][name] = (
                None if not down else (round(back[0] - (s + d), 1) if back else "not recovered")
            )
            o.setdefault("unhealthy_from_to", {})[name] = [min(down), max(down)] if down else None
        out["outages"].append(o)
    reid = rows[-1]["state"].get("reid")
    if reid:
        out["reid_end"] = reid
    (run / "summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
