#!/usr/bin/env python3
"""COCO mAP of each backend on the 4700-image eval split (disjoint from INT8 calibration).

Uses Ultralytics' validator (conf 0.001, IoU 0.7, imgsz 640, batch 1, rect=False so every backend
sees identical 640x640 letterboxed inputs). Reports all-class mAP50-95 / mAP50 and the
person-class (COCO id 0) AP50-95 / AP50 from the same run; per-class AP does not depend on the
other classes, so this equals a person-only evaluation over the same images.
"""

import argparse
import json
import time
from pathlib import Path


def _count_images(data_yaml: str):
    import yaml

    cfg = yaml.safe_load(Path(data_yaml).read_text())
    lst = Path(cfg["path"]) / cfg["val"]
    return sum(1 for ln in lst.read_text().splitlines() if ln.strip()) if lst.is_file() else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/coco/eval.yaml")
    ap.add_argument(
        "--models", nargs="+", default=["models/yolo11n.pt", "models/yolo11n_fp16.engine", "models/yolo11n_int8.engine"]
    )
    ap.add_argument("--out", default="results/raw")
    ap.add_argument("--split", default="val", help="dataset split key in the yaml (CrowdHuman held-out: test)")
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()
    from ultralytics import YOLO

    for m in a.models:
        t0 = time.time()
        model = YOLO(m, task="detect")
        r = model.val(
            data=a.data,
            imgsz=a.imgsz,
            split=a.split,
            batch=1,
            conf=0.001,
            iou=0.7,
            device=0,
            rect=False,
            half=False,
            plots=False,
            verbose=False,
            project="/tmp/val",
            name=Path(m).stem,
            exist_ok=True,
        )
        p, rc, ap50, ap = r.box.class_result(0)
        res = {
            "model": m,
            "data": a.data,
            "images": _count_images(a.data),
            "all_classes": {"mAP50_95": round(float(r.box.map), 5), "mAP50": round(float(r.box.map50), 5)},
            "person": {
                "AP50_95": round(float(ap), 5),
                "AP50": round(float(ap50), 5),
                "precision": round(float(p), 5),
                "recall": round(float(rc), 5),
            },
            "speed_ms_per_image": {k: round(v, 3) for k, v in r.speed.items()},
            "seconds": round(time.time() - t0, 1),
        }
        print(json.dumps(res))
        Path(a.out).mkdir(parents=True, exist_ok=True)
        name = f"map_{Path(a.data).stem}_{a.split}_{Path(m).parent.name}_{Path(m).stem}.json"
        (Path(a.out) / name).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
