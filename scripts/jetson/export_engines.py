#!/usr/bin/env python3
"""Export YOLO11n to ONNX and build TensorRT FP16 / INT8 engines (run inside the container on the Jetson).

TensorRT engines are specific to the GPU + TensorRT version they were built on, so they are built
on the device and never committed. The ONNX is exported by Ultralytics (static 1x3x640x640,
simplified); both engines are then built from that same ONNX by scripts/jetson/build_trt.py.
INT8 is calibrated on the 300-image calib split from scripts/coco/prepare_coco.py (disjoint from
the 4700 evaluation images).
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--calib-list", default="data/coco/calib.txt")
    ap.add_argument("--out", default="models")
    ap.add_argument("--log", default="results/raw/export_log.json")
    ap.add_argument("--batch", type=int, default=1, help="static batch (cameras per inference)")
    ap.add_argument("--only", nargs="*", default=["onnx", "fp16", "int8"])
    a = ap.parse_args()

    from ultralytics import YOLO

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pt = out / Path(a.weights).name
    if not pt.exists():
        YOLO(a.weights)  # downloads the official weights into the cwd
        shutil.move(Path(a.weights).name, pt)
    onnx_path = out / f"{pt.stem}.onnx"
    if "onnx" in a.only or not onnx_path.exists():
        t0 = time.time()
        f = Path(YOLO(str(pt)).export(format="onnx", imgsz=a.imgsz, simplify=True, dynamic=False, batch=a.batch))
        if f.resolve() != onnx_path.resolve():
            shutil.move(str(f), onnx_path)
        lp = Path(a.log)
        lp.parent.mkdir(parents=True, exist_ok=True)
        prev = json.loads(lp.read_text()) if lp.exists() else {}
        prev["onnx"] = {
            "file": str(onnx_path),
            "seconds": round(time.time() - t0, 1),
            "size_mb": round(onnx_path.stat().st_size / 1e6, 2),
            "builder": "ultralytics export",
        }
        lp.write_text(json.dumps(prev, indent=2))
    # Ultralytics' exporter runs on CPU by default and select_device("cpu") sets CUDA_VISIBLE_DEVICES=-1
    # in this process; the TensorRT builder subprocess must not inherit that.
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    for prec in ("fp16", "int8"):
        if prec in a.only:
            subprocess.check_call(
                [
                    sys.executable,
                    str(HERE / "build_trt.py"),
                    "--onnx",
                    str(onnx_path),
                    "--precision",
                    prec,
                    "--out",
                    str(out / f"{pt.stem}_{prec}.engine"),
                    "--calib-list",
                    a.calib_list,
                    "--imgsz",
                    str(a.imgsz),
                    "--log",
                    a.log,
                ],
                env=env,
            )


if __name__ == "__main__":
    main()
