"""Print the per-camera summary of an edgecount live state JSON (stdout of edgecount live)."""

import json
import sys

s = open(sys.argv[1]).read()
d = json.loads(s[s.index("\n{") + 1 :] if not s.startswith("{") else s)
print({k: d[k] for k in ("status", "infer_ms_p50", "infer_ms_p95", "rss_mb", "uptime_s")}, d.get("reid"))
for c in d["cameras"]:
    print(
        c["name"],
        c["mode"],
        "fps",
        c["fps"],
        "fps_avg",
        c.get("fps_avg"),
        "frames",
        c["frames"],
        "lat",
        c["latency_ms_p50"],
        c["latency_ms_p95"],
        c["healthy"],
        c["counts"],
        c["source"]["reconnects"],
    )
