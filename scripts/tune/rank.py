"""Rank tuning results: selection score = mean accuracy over the tuning sets (each set weighted equally)."""

import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+", help="results/tune/<prefix>_<set>_<size>.json")
ap.add_argument("--top", type=int, default=12)
a = ap.parse_args()
res: dict = {}
for f in a.files:
    stem = Path(f).stem.split("_")
    tset, size = stem[-2], stem[-1]
    for r in json.loads(Path(f).read_text()):
        res.setdefault((size, r["cfg"]["name"]), {})[tset] = r["acc"]
rows = sorted(((sum(v.values()) / len(v), k, v) for k, v in res.items()), reverse=True)
for s, (size, name), v in rows[: a.top]:
    print(f"{s:.4f} {size:>4} {name:34s} " + " ".join(f"{t} {x}" for t, x in sorted(v.items())))
