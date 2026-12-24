"""Batched TensorRT detector with GPU pre/post-processing (no Ultralytics in the hot path).

Ultralytics' predictor letterboxes on the CPU (about 7 ms at 640 px and 21 ms at 1280 px per 1080p frame on an Orin
Nano) and runs one image at a time. Here frames are uploaded once and stay on the GPU:

    uint8 BGR(x) frame -> CUDA tensor -> resize + pad (letterbox) -> RGB float -> TensorRT (batch N)
    -> decode boxes -> class-aware NMS (torchvision) -> boxes in frame coordinates

Engines come from ``scripts/jetson/build_trt.py`` (optionally with ``--batch N``); the Ultralytics metadata header
those files carry is skipped. Several cameras share one engine by stacking their frames into one batch.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .detector import Detections


def _read_engine(path: Path) -> tuple[bytes, dict]:
    raw = path.read_bytes()
    n = int.from_bytes(raw[:4], "little", signed=True)
    if 0 < n < 1 << 20 and raw[4 : 4 + 1] == b"{":
        try:
            return raw[4 + n :], json.loads(raw[4 : 4 + n])
        except ValueError:
            pass
    return raw, {}


class GpuDetector:
    backend = "tensorrt-gpu"

    def __init__(
        self,
        engine: str | Path,
        conf: float = 0.1,
        iou: float = 0.7,
        classes: tuple[int, ...] | None = (0,),
        max_det: int = 300,
    ):
        import tensorrt as trt
        import torch

        self.torch = torch
        self.conf, self.iou, self.max_det = conf, iou, max_det
        self.classes = None if not classes else torch.tensor(list(classes), device="cuda")
        blob, self.meta = _read_engine(Path(engine))
        logger = trt.Logger(trt.Logger.WARNING)
        self.engine = trt.Runtime(logger).deserialize_cuda_engine(blob)
        if self.engine is None:
            raise RuntimeError(f"could not load TensorRT engine {engine}")
        self.ctx = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inp = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        self.out = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT)
        b, _, h, w = tuple(self.engine.get_tensor_shape(self.inp))
        self.batch, self.imgsz = int(b), (int(h), int(w))
        self.x = torch.empty((self.batch, 3, h, w), dtype=torch.float32, device="cuda")
        self.y = torch.empty(tuple(self.engine.get_tensor_shape(self.out)), dtype=torch.float32, device="cuda")
        self.ctx.set_tensor_address(self.inp, int(self.x.data_ptr()))
        self.ctx.set_tensor_address(self.out, int(self.y.data_ptr()))
        self.stream = torch.cuda.Stream()
        self.last_ms: dict = {}

    def _letterbox(self, frames) -> list[tuple[float, float, float]]:
        """Fill ``self.x`` from uint8 frames (numpy HxWx3/4 BGR(x) or CUDA tensors); return (gain, padx, pady)."""
        torch = self.torch
        F = torch.nn.functional
        th, tw = self.imgsz
        self.x.fill_(114 / 255.0)
        params = []
        for i, fr in enumerate(frames):
            t = fr if isinstance(fr, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(fr))
            t = t.to("cuda", non_blocking=True)[..., :3]  # drop the x of BGRx
            h, w = t.shape[:2]
            g = min(th / h, tw / w)
            nh, nw = int(round(h * g)), int(round(w * g))
            img = t.permute(2, 0, 1).flip(0).unsqueeze(0).float().div_(255.0)  # BGR -> RGB, 0..1
            img = F.interpolate(img, size=(nh, nw), mode="bilinear", align_corners=False)
            py, px = (th - nh) // 2, (tw - nw) // 2
            self.x[i, :, py : py + nh, px : px + nw] = img[0]
            params.append((g, px, py))
        return params

    def __call__(self, frames) -> list[Detections]:
        """Detect on up to ``batch`` frames; returns one :class:`Detections` per frame."""
        torch = self.torch
        import torchvision

        if len(frames) > self.batch:
            raise ValueError(f"engine batch is {self.batch}, got {len(frames)} frames")
        t0 = time.perf_counter()
        with torch.cuda.stream(self.stream):
            params = self._letterbox(frames)
            t1 = time.perf_counter()
            self.ctx.execute_async_v3(self.stream.cuda_stream)
            n = len(frames)
            p = self.y[:n].transpose(1, 2)  # (B, N, 4 + nc)
            nc = p.shape[2] - 4
            scores, cls = p[..., 4:].max(dim=2)
            keep = scores >= self.conf
            if self.classes is not None:
                keep &= torch.isin(cls, self.classes)
            bi, ai = keep.nonzero(as_tuple=True)  # all frames at once: one host sync instead of one per frame
            b, s, c = p[bi, ai, :4], scores[bi, ai], cls[bi, ai]
            xyxy = torch.cat([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], dim=1)
            k = torchvision.ops.batched_nms(xyxy, s, bi * nc + c, self.iou)  # frames never suppress each other
            lb = torch.tensor(params, device=xyxy.device, dtype=xyxy.dtype)  # (B, 3): gain, padx, pady
            fi = bi[k]
            xyxy = (xyxy[k] - lb[fi][:, [1, 2, 1, 2]]) / lb[fi][:, :1]
            rows = torch.cat([xyxy, s[k, None], c[k, None].to(xyxy.dtype), fi[:, None].to(xyxy.dtype)], 1)
            rows = rows.float().cpu().numpy()  # one transfer, rows sorted by score
        self.stream.synchronize()
        t2 = time.perf_counter()
        self.last_ms = {"preprocess": (t1 - t0) * 1e3, "infer_post": (t2 - t1) * 1e3, "batch": n}
        dets = []
        for i, fr in enumerate(frames):
            r = rows[rows[:, 6] == i][: self.max_det]
            h, w = fr.shape[:2]
            xyxy = r[:, :4].copy()
            xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w)
            xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h)
            dets.append(Detections(xyxy, r[:, 4].copy(), r[:, 5].copy(), None, dict(self.last_ms)))
        return dets

    def warmup(self, frame, n: int = 5) -> None:
        for _ in range(n):
            self([frame] * self.batch)
