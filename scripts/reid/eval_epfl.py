#!/usr/bin/env python3
"""Cross-camera and re-entry re-identification on EPFL "Laboratory" 6p (4 synchronised cameras, 6 people, 2955 frames).

Pipeline under test = the deployed one: person+head TensorRT detector -> FastByteTracker (body profile settings)
-> tracklets -> OSNet-x0.25 (MSMT17) TensorRT embeddings (mean of up to 8 crops) -> cosine similarity.
Ground truth: EPFL ground-plane occupancy labels (every 25th frame, 56x56 grid); tracklet feet are mapped to the top
view with the published ground-plane homographies and a tracklet takes the identity of the GT positions it matches.
How the label grid sits in the top view is not documented; an affine grid->top-view map is fitted to the projected
feet of the detections (independent of appearance), and its hit rate is reported.

Metrics: cross-camera tracklet rank-1 / mAP (query = tracklet, gallery = tracklets of the other cameras); same-camera
re-entry rank-1 (gallery = earlier tracklets of the same camera that ended >= 2 s before the query started);
verification TPR / FPR at the frozen live threshold. Data: research use permitted by CVLab EPFL, not redistributed.
Reference: F. Fleuret, J. Berclaz, R. Lengagne, P. Fua, "Multi-Camera People Tracking with a Probabilistic
Occupancy Map", IEEE TPAMI 30(2), 2008.
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from edgecount.fasttrack import FastByteTracker  # noqa: E402
from edgecount.gpu_detector import GpuDetector  # noqa: E402
from edgecount.profiles import PROFILES  # noqa: E402
from edgecount.reid import OsnetEmbedder  # noqa: E402


def homographies(path: Path) -> list[np.ndarray]:
    txt = path.read_text()
    out = []
    for block in re.split(r"# Camera \d", txt)[1:]:
        rows = [ln for ln in block.splitlines() if ln.strip() and not ln.startswith("#") and len(ln.split()) == 3]
        out.append(np.array([list(map(float, r.split())) for r in rows[:3]]))
    return out


def load_gt(path: Path):
    lines = path.read_text().splitlines()
    n_frames, n_people, gw, gh = map(int, lines[1].split()[:4])
    gt = {}
    for f, ln in enumerate(lines[2 : 2 + n_frames]):
        v = [int(x) for x in ln.split()]
        if any(x >= 0 for x in v):
            gt[f] = v
    return gt, gw, gh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/epfl_lab")
    ap.add_argument("--engine", default="models/hp_640_b3/head_person_n_int8mm.engine")
    ap.add_argument("--reid", default="models/reid/osnet_x0_25_msmt17_b16_fp16.engine")
    ap.add_argument("--threshold", type=float, default=0.693)
    ap.add_argument("--out", default="results/reid/epfl_lab6p.json")
    a = ap.parse_args()
    root = Path(a.root)
    Hs = homographies(root / "calibration-6p.txt")
    gt, gw, _ = load_gt(root / "gt_lab_6p.txt")
    det = GpuDetector(a.engine, conf=0.05, classes=(0,))
    emb = OsnetEmbedder(a.reid)
    prof = PROFILES["body"]["tracker_params"]
    fps = 25.0

    tracks = {}  # (cam, tid) -> list of (frame, x1, y1, x2, y2)
    size = None
    cache = root / "tracks_cache.json"
    if cache.is_file():
        d = json.loads(cache.read_text())
        size, tracks = tuple(d["size"]), {tuple(map(int, k.split(":"))): v for k, v in d["tracks"].items()}
    for cam in range(4 if not tracks else 0):
        cap = cv2.VideoCapture(str(root / f"6p-c{cam}.avi"))
        trk = FastByteTracker(frame_rate=fps, **prof)
        frames, f = [], 0
        while True:
            ok, fr = cap.read()
            if ok:
                frames.append(fr)
            if len(frames) == det.batch or (not ok and frames):
                for d in det(frames):
                    keep = d.conf >= 0.05
                    for r in trk.update(d.xyxy[keep], d.conf[keep], d.cls[keep]):
                        tracks.setdefault((cam, int(r[4])), []).append((f, *map(float, r[:4])))
                    f += 1
                size = frames[0].shape[:2]
                frames = []
            if not ok:
                break
        print(f"camera {cam}: {f} frames, {len({k for k in tracks if k[0] == cam})} tracklets", flush=True)

    if not cache.is_file():
        cache.write_text(json.dumps({"size": list(size), "tracks": {f"{k[0]}:{k[1]}": v for k, v in tracks.items()}}))
    by_frame = defaultdict(list)  # (cam, frame) -> [(tid, box)]
    for (cam, tid), rows in tracks.items():
        for f, *b in rows:
            by_frame[(cam, f)].append((tid, np.array(b)))

    # Ground truth -> top view. The homographies map image points to a top view; how the 56x56 label grid sits in
    # that top view is not documented, so an affine grid->top-view map is fitted to the detections' projected feet
    # (coarse search, then iterative closest-point least squares). Uses detections only, never appearance.
    tv = defaultdict(list)  # frame -> [(cam, tid, top-view xy)]
    for (cam, tid), rows in tracks.items():
        for f, x1, _y1, x2, y2 in rows:
            if f in gt:
                q = Hs[cam] @ np.array([(x1 + x2) / 2, y2, 1.0])
                tv[f].append((cam, tid, q[:2] / q[2]))
    pts_f = {f: np.array([x[2] for x in v]) for f, v in tv.items()}
    G = np.array([(f, c % gw, c // gw) for f, v in gt.items() for c in v if c >= 0], float)

    def hits(A, order, thr):
        n = 0
        for f, gx, gy in G:
            g = np.array([gx, gy, 1.0]) if order == "row" else np.array([gy, gx, 1.0])
            P = pts_f.get(int(f))
            n += P is not None and len(P) and np.hypot(*(P - A @ g).T).min() < thr
        return n / len(G)

    best = (0, None, None)
    for order in ("row", "col"):
        for sc in np.arange(3, 12.1, 0.5):
            for ox in range(-60, 61, 10):
                for oy in range(-60, 61, 10):
                    A = np.array([[sc, 0, ox], [0, sc, oy]], float)
                    h = hits(A, order, 8)
                    if h > best[0]:
                        best = (h, order, A)
    _, order, A = best
    for _ in range(15):
        src, dst = [], []
        for f, gx, gy in G:
            g = np.array([gx, gy, 1.0]) if order == "row" else np.array([gy, gx, 1.0])
            P = pts_f.get(int(f))
            if P is None or not len(P):
                continue
            dd = np.hypot(*(P - A @ g).T)
            if dd.min() < 15:
                src.append(g)
                dst.append(P[dd.argmin()])
        A = np.linalg.lstsq(np.array(src), np.array(dst), rcond=None)[0].T
    calib = {"order": order, "affine": A.round(4).tolist(), "hit_rate_8": round(hits(A, order, 8), 3),
             "hit_rate_12": round(hits(A, order, 12), 3), "gt_points": len(G)}  # fmt: skip
    print("calibration fit", calib, flush=True)

    votes = defaultdict(Counter)
    for f, v in gt.items():
        gts = [(p, A @ (np.array([c % gw, c // gw, 1.0]) if order == "row" else np.array([c // gw, c % gw, 1.0])))
               for p, c in enumerate(v) if c >= 0]  # fmt: skip
        for cam in range(4):
            cands = [(tid, xy) for c, tid, xy in tv.get(f, []) if c == cam]
            if not cands or not gts:
                continue
            cost = np.array([[np.hypot(*(xy - g)) for _, xy in cands] for _, g in gts])
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < 12:
                    votes[(cam, cands[j][0])][gts[i][0]] += 1
    ident = {}
    for key, c in votes.items():
        pid, n = c.most_common(1)[0]
        if n >= 2 and n / sum(c.values()) >= 0.6:
            ident[key] = pid
    print(f"identified tracklets: {len(ident)} of {len(tracks)}", flush=True)

    # embeddings: up to 8 evenly spaced crops per identified tracklet (box inside the image, height >= 50 px)
    want = defaultdict(list)  # (cam, frame) -> [(key, box)]
    for key in ident:
        hh, ww = size
        rows = [r for r in tracks[key] if r[4] - r[2] >= 50 and min(r[1], r[2]) > 1 and r[3] < ww - 1 and r[4] < hh - 1]
        for r in [rows[i] for i in np.linspace(0, len(rows) - 1, min(8, len(rows))).astype(int)] if rows else []:
            want[(key[0], r[0])].append((key, r[1:]))
    feats = defaultdict(list)
    for cam in range(4):
        cap = cv2.VideoCapture(str(root / f"6p-c{cam}.avi"))
        f = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if (cam, f) in want:
                items = want[(cam, f)]
                for (key, _), e in zip(items, emb.embed_boxes(fr, np.array([b for _, b in items]))):
                    feats[key].append(e)
            f += 1
    keys = [k for k in ident if feats.get(k)]
    F = np.stack([np.mean(feats[k], 0) for k in keys])
    F /= np.linalg.norm(F, axis=1, keepdims=True)
    P = np.array([ident[k] for k in keys])
    C = np.array([k[0] for k in keys])
    start = np.array([tracks[k][0][0] for k in keys])
    end = np.array([tracks[k][-1][0] for k in keys])
    S = F @ F.T

    def rank_eval(gallery_mask):
        r1, aps, n = 0, [], 0
        for i in range(len(keys)):
            g = gallery_mask(i)
            if not (g & (P == P[i])).any():
                continue
            order_ = np.flatnonzero(g)[np.argsort(-S[i, g])]
            hits = P[order_] == P[i]
            n += 1
            r1 += hits[0]
            pos = np.flatnonzero(hits)
            aps.append(np.mean((np.arange(len(pos)) + 1) / (pos + 1)))
        return {"queries": n, "rank1": round(r1 / max(n, 1), 4), "mAP": round(float(np.mean(aps)), 4) if aps else None}

    cross = rank_eval(lambda i: C != C[i])
    reentry = rank_eval(lambda i: (C == C[i]) & (end <= start[i] - 2 * fps))
    iu = np.triu_indices(len(keys), 1)
    diff_cam = C[iu[0]] != C[iu[1]]
    same = (P[iu[0]] == P[iu[1]]) & diff_cam
    other = (P[iu[0]] != P[iu[1]]) & diff_cam
    s = S[iu]
    # Label-free site calibration (what the live service can do): tracklets visible at the same time on the same
    # camera are different people, so their similarities are negatives; threshold = highest negative + 0.01.
    ov = np.minimum(end[iu[0]], end[iu[1]]) - np.maximum(start[iu[0]], start[iu[1]])
    covis = (C[iu[0]] == C[iu[1]]) & (ov >= 10)
    self_thr = float(s[covis].max()) + 0.01 if covis.any() else None
    res = {
        "data": "EPFL Laboratory 6p, 4 cameras, 360x288, 25 fps",
        "detector": a.engine, "reid": a.reid, "calibration_fit": calib,
        "tracklets": len(tracks), "identified_tracklets": len(ident), "embedded_tracklets": len(keys),
        "cross_camera": cross, "same_camera_reentry": reentry,
        "self_calibrated_threshold": None if self_thr is None else round(self_thr, 4),
        "self_calibration_negative_pairs": int(covis.sum()),
        "verify_self_cal_tpr": round(float((s[same] >= self_thr).mean()), 4) if self_thr and same.any() else None,
        "verify_self_cal_fpr": round(float((s[other] >= self_thr).mean()), 4) if self_thr and other.any() else None,
        "verify_threshold": a.threshold,
        "verify_cross_camera_tpr": round(float((s[same] >= a.threshold).mean()), 4) if same.any() else None,
        "verify_cross_camera_fpr": round(float((s[other] >= a.threshold).mean()), 4) if other.any() else None,
        "pairs_same": int(same.sum()), "pairs_different": int(other.sum()),
    }  # fmt: skip
    print(json.dumps(res))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
