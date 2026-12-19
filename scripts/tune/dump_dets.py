#!/usr/bin/env python3
"""Run a detector once over sequences and cache detections + appearance embeddings (npz).

Lets tracker / stitcher / counter settings be tuned offline (scripts/tune/replay.py) without
re-running the detector. Detections use conf >= 0.05 (trackers apply their own thresholds).
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from edgecount.heads import hsv_embedding  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--spec", required=True, help="sequence spec yaml (configs/tune/*.yaml or configs/mot17/lines.yaml)"
    )
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="data/dets")
    a = ap.parse_args()
    import cv2
    from ultralytics import YOLO

    spec = yaml.safe_load(Path(a.spec).read_text())
    model = YOLO(a.weights, task="detect")
    for seq, s in spec["sequences"].items():
        img_dir = Path(s.get("dir", Path(spec.get("root", "data/MOT17/train")) / seq / "img1"))
        files = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".png"))
        out = Path(a.out) / a.tag / f"{seq}.npz"
        if out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        boxes, confs, clss, embs, offs, times = [], [], [], [], [0], []
        for p in files:
            im = cv2.imread(str(p))
            t = time.perf_counter()
            r = model.predict(im, imgsz=a.imgsz, conf=0.05, iou=0.7, max_det=500, verbose=False, device=0)[0]
            times.append((time.perf_counter() - t) * 1000)
            b = r.boxes.cpu().numpy()
            boxes.append(b.xyxy)
            confs.append(b.conf)
            clss.append(b.cls)
            embs.append(np.stack([hsv_embedding(im, x) for x in b.xyxy]) if len(b) else np.zeros((0, 64), np.float32))
            offs.append(offs[-1] + len(b))
        np.savez_compressed(
            out,
            xyxy=np.concatenate(boxes),
            conf=np.concatenate(confs),
            cls=np.concatenate(clss),
            emb=np.concatenate(embs).astype(np.float16),
            offsets=np.array(offs),
            det_ms=np.array(times, np.float32),
            size=np.array(im.shape[:2]),
        )
        print(seq, len(files), "frames", offs[-1], "dets", f"{np.median(times):.1f} ms/frame")


if __name__ == "__main__":
    main()
