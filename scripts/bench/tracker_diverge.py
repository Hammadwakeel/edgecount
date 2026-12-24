"""Find the first frame where Ultralytics ByteTrack and FastByteTracker disagree (ids or boxes)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from edgecount.config import TrackerConfig  # noqa: E402
from edgecount.detector import Detections, Tracker  # noqa: E402
from edgecount.engine import DetBoxes  # noqa: E402

f, want_cls = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0
params = {"track_buffer": 90, "match_thresh": 0.9, "track_low_thresh": 0.05, "new_track_thresh": 0.3}
z = np.load(f)
off, xyxy, conf, cls = z["offsets"], z["xyxy"], z["conf"], z["cls"]
tu = Tracker(TrackerConfig(type="bytetrack", params=params), frame_rate=25)
tf = Tracker(TrackerConfig(type="fastbyte", params=params), frame_rate=25)
for i in range(len(off) - 1):
    sl = slice(off[i], off[i + 1])
    k = (cls[sl] == want_cls) & (conf[sl] >= 0.05)
    b, c = xyxy[sl][k], conf[sl][k]
    zeros = np.zeros(len(c), np.float32)
    d = Detections(b, c, zeros, DetBoxes(b, c, zeros))
    ou, of = tu.update(d, None), tf.update(d, None)
    du = {int(r[4]): r for r in ou}
    df = {int(r[4]): r for r in of}
    bad = sorted(set(du) ^ set(df))
    worst = max((np.abs(du[j][:4] - df[j][:4]).max() for j in set(du) & set(df)), default=0)
    if bad or worst > 0.5:
        print(f"frame {i + 1}: dets {len(c)} ids only-U {sorted(set(du) - set(df))} only-F {sorted(set(df) - set(du))}"
              f" max box diff on shared ids {worst:.3f}")  # fmt: skip
        for j in bad[:6]:
            r = du.get(j, df.get(j))
            print("  ", "U" if j in du else "F", j, np.round(r[:4], 1), "score", round(float(r[5]), 3))
        bt = tu._t
        print("  U tracked", len(bt.tracked_stracks), "lost", len(bt.lost_stracks),
              "| F tracked", int((tf._t.state == 1).sum()), "lost", int((tf._t.state == 2).sum()))  # fmt: skip
        break
else:
    print("identical over", len(off) - 1, "frames")
