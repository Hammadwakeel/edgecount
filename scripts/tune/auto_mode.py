"""Auto counting mode per camera: head mode for dense scenes, body mode otherwise.

Density = median number of confident head detections (conf >= 0.3) per frame in the first ``window_s`` seconds,
per megapixel of image. The threshold is chosen on the TUNING sequences only: every threshold between the
sorted tuning densities is scored with the per-sequence results of the two tuned configurations, and the
midpoint (geometric mean) of the best interval is kept. ``--apply`` then reports a frozen threshold on other data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml


def density(npz: Path, fps: float, window_s: float, head_class: int = 1, conf: float = 0.3) -> float:
    z = np.load(npz)
    off, c, k = z["offsets"], z["conf"], z["cls"]
    h, w = (int(v) for v in z["size"])
    n = min(len(off) - 1, max(1, int(round(fps * window_s))))
    counts = [int(((k[off[i] : off[i + 1]] == head_class) & (c[off[i] : off[i + 1]] >= conf)).sum()) for i in range(n)]
    return float(np.median(counts)) / (h * w / 1e6)


def rows_by_seq(path: Path, name: str) -> dict:
    for r in json.loads(path.read_text()):
        if r["cfg"]["name"] == name:
            return {x["seq"]: x for x in r["rows"]}
    raise SystemExit(f"{name} not in {path}")


def score(seqs, dens, body, head, thr):
    """Mean over datasets of pooled accuracy (each dataset weighted equally), plus pooled per dataset."""
    per = {}
    for ds, seq in seqs:
        x = head[seq] if dens[seq] >= thr else body[seq]
        e, t = per.get(ds, (0, 0))
        per[ds] = (e + x["err"], t + sum(x["true"]))
    accs = {ds: 1 - e / t for ds, (e, t) in per.items()}
    return sum(accs.values()) / len(accs), accs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", nargs="+", required=True, help="spec yaml per dataset")
    ap.add_argument("--dets", required=True, help="data/dets/<tag> with <seq>.npz")
    ap.add_argument("--body", nargs=2, metavar=("JSON_GLOB_PREFIX", "CONFIG"), required=True)
    ap.add_argument("--head", nargs=2, metavar=("JSON_GLOB_PREFIX", "CONFIG"), required=True)
    ap.add_argument("--window-s", type=float, default=10.0)
    ap.add_argument("--apply", type=float, default=None, help="frozen threshold (test run); omit to tune")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    seqs, dens, body, head = [], {}, {}, {}
    for sp in a.specs:
        spec = yaml.safe_load(Path(sp).read_text())
        ds = Path(sp).stem
        body.update(rows_by_seq(Path(a.body[0].format(ds=ds)), a.body[1]))
        head.update(rows_by_seq(Path(a.head[0].format(ds=ds)), a.head[1]))
        for seq, s in spec["sequences"].items():
            seqs.append((ds, seq))
            dens[seq] = density(Path(a.dets) / f"{seq}.npz", float(s.get("fps", 30)), a.window_s)
    if a.apply is None:
        cand = sorted(set(dens.values()))
        # candidate cuts: geometric midpoints between neighbouring densities; ties -> widest gap (log ratio)
        cuts = [((x * y) ** 0.5, np.log(y / x)) for x, y in zip(cand, cand[1:])]
        cuts += [(cand[0] / 2, 0.0), (cand[-1] * 2, 0.0)]
        thr = max(cuts, key=lambda c: (round(score(seqs, dens, body, head, c[0])[0], 6), c[1]))[0]
    else:
        thr = a.apply
    s, accs = score(seqs, dens, body, head, thr)
    res = {
        "threshold_heads_per_mpx": round(thr, 3),
        "mode": "tuned" if a.apply is None else "applied",
        "score": round(s, 4),
        "pooled": {k: round(v, 4) for k, v in accs.items()},
        "sequences": {
            q: {
                "density": round(dens[q], 3),
                "mode": "head" if dens[q] >= thr else "body",
                "pred": (head if dens[q] >= thr else body)[q]["pred"],
                "true": body[q]["true"],
            }
            for _, q in seqs
        },
    }
    for q, v in res["sequences"].items():
        print(f"{q:18s} density {v['density']:8.2f}  -> {v['mode']:4s} pred {v['pred']} true {v['true']}")
    print(json.dumps({k: res[k] for k in ("threshold_heads_per_mpx", "score", "pooled")}))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
