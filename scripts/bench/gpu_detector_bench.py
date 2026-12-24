#!/usr/bin/env python3
"""Stage timings of GpuDetector on synthetic or real frames: upload+letterbox, TensorRT execute, decode+NMS."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from edgecount.gpu_detector import GpuDetector  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("engine")
ap.add_argument("--video", default=None, help="take frames from this video (cv2), else random")
ap.add_argument("--size", default="1280x720")
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--conf", type=float, default=0.05)
a = ap.parse_args()
w, h = map(int, a.size.split("x"))
det = GpuDetector(a.engine, conf=a.conf, classes=(0, 1))
torch = det.torch
if a.video:
    import cv2

    cap = cv2.VideoCapture(a.video)
    frames = []
    while len(frames) < det.batch * 4:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(cv2.resize(f, (w, h)), cv2.COLOR_BGR2BGRA))
else:
    frames = [np.random.randint(0, 255, (h, w, 4), np.uint8) for _ in range(det.batch * 4)]
det.warmup(frames[0], 5)
pre, exe, post, tot, ndet = [], [], [], [], []
for i in range(a.n):
    batch = [frames[(i * det.batch + k) % len(frames)] for k in range(det.batch)]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.cuda.stream(det.stream):
        params = det._letterbox(batch)
    det.stream.synchronize()
    t1 = time.perf_counter()
    det.ctx.execute_async_v3(det.stream.cuda_stream)
    det.stream.synchronize()
    t2 = time.perf_counter()
    out = det(batch)
    t3 = time.perf_counter()
    pre.append((t1 - t0) * 1e3)
    exe.append((t2 - t1) * 1e3)
    tot.append((t3 - t2) * 1e3)
    ndet.append(sum(len(d.conf) for d in out))
res = {
    "engine": a.engine, "batch": det.batch, "imgsz": det.imgsz, "frame": [w, h], "video": a.video,
    "letterbox_ms_p50": round(float(np.median(pre)), 2), "execute_ms_p50": round(float(np.median(exe)), 2),
    "full_call_ms_p50": round(float(np.median(tot)), 2), "full_call_ms_p95": round(float(np.percentile(tot, 95)), 2),
    "post_ms_p50_est": round(float(np.median(tot) - np.median(pre) - np.median(exe)), 2),
    "dets_per_batch": round(float(np.mean(ndet)), 1),
}  # fmt: skip
print(json.dumps(res))
