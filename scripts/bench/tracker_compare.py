"""Compare Ultralytics ByteTrack and the vectorised FastByteTracker on dumped detections: speed and agreement."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from edgecount.config import TrackerConfig  # noqa: E402
from edgecount.detector import Detections, Tracker  # noqa: E402
from edgecount.engine import DetBoxes  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("npz", nargs="+")
ap.add_argument("--cls", type=int, default=0)
ap.add_argument("--conf", type=float, default=0.05)
ap.add_argument(
    "--params", default='{"track_buffer": 90, "match_thresh": 0.9, "track_low_thresh": 0.05, "new_track_thresh": 0.3}'
)
a = ap.parse_args()
import json  # noqa: E402

params = json.loads(a.params)
for f in a.npz:
    z = np.load(f)
    off, xyxy, conf, cls = z["offsets"], z["xyxy"], z["conf"], z["cls"]
    res = {}
    for kind in ("bytetrack", "fastbyte"):
        t = Tracker(TrackerConfig(type=kind, params=params), frame_rate=25)
        outs, ms = [], []
        for i in range(len(off) - 1):
            sl = slice(off[i], off[i + 1])
            k = (cls[sl] == a.cls) & (conf[sl] >= a.conf)
            b, c = xyxy[sl][k], conf[sl][k]
            zeros = np.zeros(len(c), np.float32)
            d = Detections(b, c, zeros, DetBoxes(b, c, zeros))
            t0 = time.perf_counter()
            o = t.update(d, None)
            ms.append((time.perf_counter() - t0) * 1e3)
            outs.append(o)
        res[kind] = (outs, ms)
    (ou, mu), (of, mf) = res["bytetrack"], res["fastbyte"]
    same_n = np.mean([len(x) == len(y) for x, y in zip(ou, of)])
    box_diff = [
        np.abs(np.sort(x[:, :4], 0) - np.sort(y[:, :4], 0)).max() for x, y in zip(ou, of) if len(x) == len(y) and len(x)
    ]
    ids_u = len({int(r[4]) for x in ou for r in x})
    ids_f = len({int(r[4]) for x in of for r in x})
    print(
        f"{Path(f).stem}: dets/frame {np.mean(np.diff(off)):.0f}"
        f" ultralytics p50 {np.median(mu):.2f} ms p95 {np.percentile(mu, 95):.2f}"
        f" | fast p50 {np.median(mf):.2f} ms p95 {np.percentile(mf, 95):.2f} | same track count {same_n:.1%}"
        f" max box diff {max(box_diff) if box_diff else 0:.3f} px | ids {ids_u} vs {ids_f}"
    )
