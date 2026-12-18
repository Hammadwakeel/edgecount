#!/usr/bin/env python3
"""Export YOLO11n to ONNX, TensorRT FP16 and TensorRT INT8 (run inside the container on the Jetson).

TensorRT engines are specific to the GPU + TensorRT version they were built on, so they are
built on the device and never committed. INT8 is calibrated on the 300-image calib split made
by scripts/coco/prepare_coco.py (disjoint from the 4700 evaluation images).
"""
import argparse
import json
import shutil
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--calib", default="data/coco/calib.yaml")
    ap.add_argument("--out", default="models")
    ap.add_argument("--log", default="results/raw/export_log.json")
    ap.add_argument("--only", nargs="*", default=["onnx", "fp16", "int8"])
    a = ap.parse_args()

    from ultralytics import YOLO

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pt = out / Path(a.weights).name
    if not pt.exists():
        YOLO(a.weights)  # downloads the official weights into the cwd
        shutil.move(Path(a.weights).name, pt)
    log = {}
    jobs = {
        "onnx": dict(format="onnx", imgsz=a.imgsz, simplify=True, dynamic=False),
        "fp16": dict(format="engine", imgsz=a.imgsz, half=True, dynamic=False, batch=1, workspace=2),
        "int8": dict(format="engine", imgsz=a.imgsz, int8=True, data=a.calib, fraction=1.0, dynamic=False,
                     batch=1, workspace=2),
    }
    for name in a.only:
        kw = jobs[name]
        t0 = time.time()
        f = Path(YOLO(str(pt)).export(**kw))
        dest = out / (f"{pt.stem}.onnx" if name == "onnx" else f"{pt.stem}_{name}.engine")
        if f.resolve() != dest.resolve():
            shutil.move(str(f), dest)
        log[name] = {"file": str(dest), "seconds": round(time.time() - t0, 1),
                     "size_mb": round(dest.stat().st_size / 1e6, 2), "args": kw}
        print(name, log[name])
    Path(a.log).parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(Path(a.log).read_text()) if Path(a.log).exists() else {}
    prev.update(log)
    Path(a.log).write_text(json.dumps(prev, indent=2))


if __name__ == "__main__":
    main()
