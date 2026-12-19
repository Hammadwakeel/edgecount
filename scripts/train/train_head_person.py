#!/usr/bin/env python3
"""Fine-tune YOLO11 (COCO weights) into a person+head detector on CrowdHuman (run in the container).

Weights trained on CrowdHuman are for research / non-commercial use only (dataset licence).
"""

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--data", default="data/crowdhuman_yolo/crowdhuman.yaml")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--name", default="head_person_n")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-det", type=int, default=300, help="per-image cap during training-time validation")
    ap.add_argument("--no-val", action="store_true", help="skip per-epoch validation (memory); last epoch is kept")
    ap.add_argument("--fraction", type=float, default=1.0)
    a = ap.parse_args()
    from ultralytics import YOLO

    last = Path("runs/train") / a.name / "weights" / "last.pt"
    if last.exists():  # resume after an interruption (e.g. out-of-memory kill)
        YOLO(str(last)).train(resume=True)
    else:
        _train(YOLO(a.model), a)
    _final_eval(a)


def _train(model, a) -> None:
    model.train(
        data=a.data,
        epochs=a.epochs,
        imgsz=a.imgsz,
        batch=a.batch,
        workers=a.workers,
        device=0,
        project="runs/train",
        name=a.name,
        exist_ok=True,
        patience=10,
        cos_lr=True,
        close_mosaic=5,
        fraction=a.fraction,
        plots=False,
        max_det=a.max_det,
        cache=False,
        val=not a.no_val,
    )


def _final_eval(a) -> None:
    from ultralytics import YOLO

    w = Path("runs/train") / a.name / "weights"
    best = w / "best.pt" if (w / "best.pt").exists() else w / "last.pt"
    m = YOLO(str(best)).val(
        data=a.data,
        split="test",
        imgsz=a.imgsz,
        batch=1,
        max_det=500,
        plots=False,
        project="runs/train",
        name=a.name + "_valfull",
        exist_ok=True,
    )
    res = {
        "weights": str(best),
        "split": "CrowdHuman val minus the first 500 images (held out)",
        "imgsz": a.imgsz,
        "epochs": a.epochs,
        "mAP50_95": float(m.box.map),
        "mAP50": float(m.box.map50),
        "person_AP50_95": float(m.box.class_result(0)[3]),
        "head_AP50_95": float(m.box.class_result(1)[3]),
    }
    Path("results/raw").mkdir(parents=True, exist_ok=True)
    Path(f"results/raw/train_{a.name}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
