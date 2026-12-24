#!/usr/bin/env python3
"""Build static-shape TensorRT engines (FP16 or INT8) from a static ONNX, loadable by Ultralytics.

Why not `yolo export format=engine int8=True`? In Ultralytics 8.3.49 INT8 export forces a
dynamic-shape engine and, with batch=1, declares a calibration batch of 2 against a batch-1
profile. To compare FP16 and INT8 fairly, both engines here are built by the same code from the
same static 1x3x640x640 ONNX:

  fp16: BuilderFlag.FP16
  int8: BuilderFlag.INT8 + BuilderFlag.FP16 (layers without INT8 kernels fall back to FP16),
        IInt8EntropyCalibrator2 over every image in --calib-list (300 COCO val2017 images that are
        excluded from the mAP evaluation), preprocessed exactly like Ultralytics inference
        (LetterBox 640, centre, pad 114, BGR->RGB, /255).

The engine file starts with Ultralytics' metadata header (4-byte length + JSON, copied from the
ONNX metadata), so `YOLO("model.engine")` loads it with the right class names, stride and imgsz.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np


def letterbox_batch(paths, imgsz):
    import cv2
    from ultralytics.data.augment import LetterBox

    lb = LetterBox((imgsz, imgsz), auto=False, stride=32)
    for p in paths:
        im = cv2.imread(str(p))
        if im is None:
            continue
        x = lb(image=im)[..., ::-1].transpose(2, 0, 1)
        yield np.ascontiguousarray(x, dtype=np.float32)[None] / 255.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="models/yolo11n.onnx")
    ap.add_argument("--precision", choices=["fp16", "int8"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib-list", default="data/coco/calib.txt", help="txt with image paths (relative to its dir)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--workspace-gb", type=float, default=2.0)
    ap.add_argument("--log", default="results/raw/export_log.json")
    ap.add_argument(
        "--fp16-layers",
        default=None,
        help=r"int8 only: regex of layer names kept in FP16 (e.g. '/model\.23/' = YOLO11 Detect head)",
    )
    ap.add_argument("--calibrator", choices=["entropy", "minmax"], default="entropy")
    ap.add_argument("--obey", action="store_true", help="OBEY (not PREFER) the --fp16-layers constraints")
    ap.add_argument("--tag", default=None, help="key in the export log (default: precision)")
    a = ap.parse_args()

    import onnx
    import tensorrt as trt
    import torch

    t0 = time.time()
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(Path(a.onnx).read_bytes()):
        raise SystemExit("ONNX parse failed: " + "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    shape = tuple(network.get_input(0).shape)
    nb = shape[0]
    assert shape[1:] == (3, a.imgsz, a.imgsz) and nb >= 1, (
        f"expected a static Bx3x{a.imgsz}x{a.imgsz} ONNX, got {shape}"
    )

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(a.workspace_gb * (1 << 30)))
    config.set_flag(trt.BuilderFlag.FP16)
    n_calib = 0
    n_fp16 = 0
    if a.precision == "int8":
        config.set_flag(trt.BuilderFlag.INT8)
        lst = Path(a.calib_list)
        paths = [(lst.parent / ln.strip()).resolve() for ln in lst.read_text().splitlines() if ln.strip()]
        cache = Path(a.out).with_suffix(".calib.cache")
        cache.unlink(missing_ok=True)  # never reuse a stale calibration

        base = trt.IInt8MinMaxCalibrator if a.calibrator == "minmax" else trt.IInt8EntropyCalibrator2

        class Calibrator(base):
            def __init__(self):
                super().__init__()
                self.it = letterbox_batch(paths, a.imgsz)
                self.buf = torch.empty(shape, dtype=torch.float32, device="cuda")
                self.count = 0

            def get_batch_size(self):
                return nb

            def get_batch(self, names):
                try:
                    x = np.concatenate([next(self.it) for _ in range(nb)])
                except StopIteration:
                    return None
                self.buf.copy_(torch.from_numpy(x))
                self.count += 1
                return [int(self.buf.data_ptr())]

            def read_calibration_cache(self):
                return None

            def write_calibration_cache(self, data):
                cache.write_bytes(bytes(data))

        calib = Calibrator()
        config.int8_calibrator = calib
        if a.fp16_layers:
            import re

            pat = re.compile(a.fp16_layers)
            bf = trt.BuilderFlag
            flag = bf.OBEY_PRECISION_CONSTRAINTS if a.obey else bf.PREFER_PRECISION_CONSTRAINTS
            config.set_flag(flag)
            for i in range(network.num_layers):
                layer = network.get_layer(i)
                outs = [layer.get_output(j) for j in range(layer.num_outputs)]
                if pat.search(layer.name) and all(o.dtype in (trt.float32, trt.float16) for o in outs):
                    layer.precision = trt.float16
                    for j in range(layer.num_outputs):
                        layer.set_output_type(j, trt.float16)
                    n_fp16 += 1

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise SystemExit("engine build failed")
    if a.precision == "int8":
        n_calib = calib.count

    meta = {p.key: p.value for p in onnx.load(a.onnx).metadata_props}
    meta["batch"] = nb
    # Ultralytics eval()s string-valued 'args'/'imgsz'/'names', so use Python reprs like its ONNX metadata
    meta["args"] = str(
        {"batch": nb, "half": a.precision == "fp16", "int8": a.precision == "int8", "imgsz": a.imgsz, "dynamic": False}
    )
    blob = json.dumps(meta).encode()
    out = Path(a.out)
    with out.open("wb") as fh:
        fh.write(len(blob).to_bytes(4, byteorder="little", signed=True))
        fh.write(blob)
        fh.write(bytes(serialized))

    rec = {
        "file": str(out),
        "seconds": round(time.time() - t0, 1),
        "size_mb": round(out.stat().st_size / 1e6, 2),
        "precision": a.precision,
        "static_shape": list(shape),
        "tensorrt": trt.__version__,
        "calibration_images": n_calib,
        "fp16_layers_regex": a.fp16_layers,
        "calibrator": a.calibrator if a.precision == "int8" else None,
        "obey_constraints": bool(a.obey),
        "fp16_constrained_layers": n_fp16,
        "builder": "scripts/jetson/build_trt.py",
    }
    print(json.dumps(rec))
    lp = Path(a.log)
    lp.parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(lp.read_text()) if lp.exists() else {}
    prev[a.tag or a.precision] = rec
    lp.write_text(json.dumps(prev, indent=2))


if __name__ == "__main__":
    main()
