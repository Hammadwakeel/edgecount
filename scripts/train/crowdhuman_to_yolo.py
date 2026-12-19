#!/usr/bin/env python3
"""Convert CrowdHuman (odgt) to a 2-class YOLO dataset: 0 = person (full-body box), 1 = head.

The person class uses CrowdHuman's *full* box (``fbox``), which covers occluded body parts, so the
detector learns amodal bodies (useful for foot points under occlusion). Boxes tagged ``mask``
(crowd / reflections) and boxes or heads flagged ``ignore`` are dropped.
CrowdHuman is for non-commercial research only (https://www.crowdhuman.org); nothing is committed.

Layout produced under --out:  images/{train,val,valfull}/*.jpg (symlinks)  labels/...  crowdhuman.yaml
``val`` = first --n-val images of CrowdHuman val (used for model selection during training);
``valfull`` = the remaining val images (held out, reported once).
"""

import argparse
import json
import os
import zipfile
from pathlib import Path

import cv2


def boxes(rec, w, h):
    out = []
    for b in rec.get("gtboxes", []):
        if b.get("tag") != "person" or b.get("extra", {}).get("ignore", 0) == 1:
            continue
        for cls, key, ign in ((0, "fbox", None), (1, "hbox", "head_attr")):
            if key not in b or (ign and b.get(ign, {}).get("ignore", 0) == 1):
                continue
            x, y, bw, bh = b[key]
            x1, y1, x2, y2 = max(0, x), max(0, y), min(w, x + bw), min(h, y + bh)
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            out.append(f"{cls} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data")
    ap.add_argument("--out", default="data/crowdhuman_yolo")
    ap.add_argument("--n-val", type=int, default=500)
    a = ap.parse_args()
    src, out = Path(a.src).resolve(), Path(a.out).resolve()
    raw = src / "crowdhuman_raw"
    zips = [f"CrowdHuman_train0{i}.zip" for i in (1, 2, 3)] + ["CrowdHuman_val.zip"]
    for z in [z for z in zips if (src / z).exists()]:
        marker = raw / (z + ".done")
        if not marker.exists():
            raw.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(src / z) as zf:
                zf.extractall(raw)
            marker.touch()
    images = {p.stem: p for p in raw.rglob("*.jpg")}
    for split, odgt in (("train", "annotation_train.odgt"), ("val", "annotation_val.odgt")):
        recs = [json.loads(line) for line in (src / odgt).read_text().splitlines() if line.strip()]
        recs = [r for r in recs if r["ID"] in images]  # train: only the train01 part is downloaded
        recs.sort(key=lambda r: r["ID"])
        parts = {"train": recs} if split == "train" else {"val": recs[: a.n_val], "valfull": recs[a.n_val :]}
        for name, rs in parts.items():
            (out / "images" / name).mkdir(parents=True, exist_ok=True)
            (out / "labels" / name).mkdir(parents=True, exist_ok=True)
            n_box = 0
            for r in rs:
                img = images[r["ID"]]
                h, w = cv2.imread(str(img)).shape[:2]
                lines = boxes(r, w, h)
                n_box += len(lines)
                dst = out / "images" / name / img.name
                if not dst.exists():
                    os.symlink(img, dst)
                (out / "labels" / name / f"{img.stem}.txt").write_text("\n".join(lines) + "\n")
            print(name, len(rs), "images", n_box, "boxes")
    (out / "crowdhuman.yaml").write_text(
        f"path: {out}\ntrain: images/train\nval: images/val\ntest: images/valfull\nnames:\n  0: person\n  1: head\n"
    )


if __name__ == "__main__":
    main()
