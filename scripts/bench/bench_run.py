#!/usr/bin/env python3
"""One benchmark run: N concurrent streams of the same clip through the full EdgeCount pipeline.

Headless analytics mode (no annotation, no video encoding): decode -> detect -> track -> count.
Writes results/raw/bench_<tag>/{config.yaml,summary.json,timings_*.csv,events.*}.
"""

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from edgecount.config import parse_config  # noqa: E402
from edgecount.pipeline import run  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--streams", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--half", action="store_true", help="FP16 for .pt weights")
    ap.add_argument("--out", default="results/raw")
    a = ap.parse_args()
    out = Path(a.out) / f"bench_{a.tag}"
    raw = {
        "model": {"weights": a.weights, "imgsz": 640, "conf": 0.1, "classes": [0], "half": a.half},
        "tracker": {"type": "bytetrack"},
        "output": {"dir": str(out), "save_video": False, "state_every_s": 0},
        "sources": [
            {
                "name": f"s{i}",
                "uri": a.clip,
                "coords": "normalized",
                "lines": [{"name": "line", "p1": [0.05, 0.75], "p2": [0.95, 0.75]}],
            }
            for i in range(a.streams)
        ],
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(raw, sort_keys=False))
    s = run(parse_config(raw), max_frames=a.max_frames)
    print(
        json.dumps(
            {
                "tag": a.tag,
                "aggregate_fps": s["aggregate_fps"],
                "per_stream": [(x["fps"], x["e2e_ms_p50"], x["e2e_ms_p95"]) for x in s["sources"]],
                "errors": s["errors"],
            }
        )
    )


if __name__ == "__main__":
    main()
