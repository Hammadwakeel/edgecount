#!/usr/bin/env python3
"""Market-1501 evaluation of the deployed OSNet-x0.25 TensorRT engine, and the match threshold.

1) Threshold (tuning, train identities only): cosine similarity at which the false-match rate on
   bounding_box_train pairs of different people (different cameras) is <= --fpr (default 1%).
2) Test, once: standard single-query protocol (query vs bounding_box_test, junk = pid -1 ignored, same
   pid + same camera removed): CMC rank-1/5 and mAP; plus verification TPR/FPR at the frozen threshold.
The model was trained on MSMT17, so Market-1501 is a cross-domain test (no Market images seen in training).
Market-1501 is research-only and is never redistributed; only these numbers are published.
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from edgecount.reid import OsnetEmbedder  # noqa: E402

PAT = re.compile(r"([-\d]+)_c(\d)")


def load(d: Path):
    files = sorted(p for p in d.glob("*.jpg"))
    pids, cams = [], []
    for p in files:
        pid, cam = map(int, PAT.search(p.name).groups())
        pids.append(pid)
        cams.append(cam)
    return files, np.array(pids), np.array(cams)


def embed(emb: OsnetEmbedder, files, bs=256):
    out = []
    for i in range(0, len(files), bs):
        out.append(emb.embed_images([cv2.imread(str(f)) for f in files[i : i + bs]]))
    return np.concatenate(out)


def evaluate(qf, qp, qc, gf, gp, gc):
    sims = qf @ gf.T
    ap, r1, r5 = [], 0, 0
    for i in range(len(qf)):
        keep = ~((gp == qp[i]) & (gc == qc[i]))
        s, m = sims[i, keep], (gp[keep] == qp[i])
        if not m.any():
            continue
        order = np.argsort(-s)
        hits = m[order]
        r1 += hits[0]
        r5 += hits[:5].any()
        pos = np.flatnonzero(hits)
        ap.append(np.mean((np.arange(len(pos)) + 1) / (pos + 1)))
    n = len(ap)
    return {"rank1": round(r1 / n, 4), "rank5": round(r5 / n, 4), "mAP": round(float(np.mean(ap)), 4), "queries": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/Market-1501-v15.09.15")
    ap.add_argument("--engine", default="models/reid/osnet_x0_25_msmt17_b16_fp16.engine")
    ap.add_argument("--fpr", type=float, default=0.01)
    ap.add_argument("--model", default="OSNet-x0.25 trained on MSMT17 (torchreid model zoo), TensorRT FP16")
    ap.add_argument("--out", default="results/reid/market1501.json")
    a = ap.parse_args()
    root = Path(a.root)
    emb = OsnetEmbedder(a.engine)

    # 1) threshold on train identities
    tf, tp, tc = load(root / "bounding_box_train")
    t0 = time.time()
    tfe = embed(emb, tf)
    rate = len(tf) / (time.time() - t0)
    rng = np.random.default_rng(0)
    i = rng.integers(0, len(tf), 400000)
    j = rng.integers(0, len(tf), 400000)
    ok = tc[i] != tc[j]
    i, j = i[ok], j[ok]
    s = np.einsum("nd,nd->n", tfe[i], tfe[j])
    neg = s[tp[i] != tp[j]]
    thr = float(np.quantile(neg, 1 - a.fpr))
    pi, pj = np.nonzero((tp[:, None] == tp[None, :]) & (tc[:, None] != tc[None, :]))
    pos = np.einsum("nd,nd->n", tfe[pi], tfe[pj])
    tune = {"threshold": round(thr, 4), "target_fpr": a.fpr, "train_tpr": round(float((pos >= thr).mean()), 4),
            "train_neg_pairs": int(len(neg)), "train_pos_pairs": int(len(pos))}  # fmt: skip
    print("tuning", json.dumps(tune))

    # 2) test once
    qf, qp, qc = load(root / "query")
    gf, gp, gc = load(root / "bounding_box_test")
    g = gp != -1  # junk images ignored (standard protocol); pid 0 distractors stay in the gallery
    gf, gp, gc = np.array(gf)[g], gp[g], gc[g]
    qe, ge = embed(emb, qf), embed(emb, list(gf))
    test = evaluate(qe, qp, qc, ge, gp, gc)
    sims = qe @ ge.T
    diffcam = qc[:, None] != gc[None, :]
    same = (qp[:, None] == gp[None, :]) & diffcam
    other = (qp[:, None] != gp[None, :]) & diffcam
    test["verify_tpr_at_threshold"] = round(float((sims[same] >= thr).mean()), 4)
    test["verify_fpr_at_threshold"] = round(float((sims[other] >= thr).mean()), 5)
    res = {"engine": a.engine, "model": a.model,
           "tuning_train_split": tune, "test": test, "embed_images_per_s": round(rate, 1),
           "gallery_images": int(len(gf)), "query_images": int(len(qf))}  # fmt: skip
    print(json.dumps(res))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
