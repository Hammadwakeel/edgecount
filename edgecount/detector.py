"""Person detector backends and ByteTrack/BoT-SORT tracking via Ultralytics.

The backend is chosen by the weights file extension, all through the same Ultralytics API:

* ``.pt``      PyTorch (optionally FP16 with ``half: true``)
* ``.onnx``    ONNX Runtime (CUDA provider if available)
* ``.engine``  TensorRT engine (FP16 or INT8, fixed at export time; see scripts/jetson/export_engines.py)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import ModelConfig, TrackerConfig


def backend_name(weights: str) -> str:
    ext = Path(weights).suffix.lower()
    return {".pt": "pytorch", ".onnx": "onnx", ".engine": "tensorrt"}.get(ext, ext.lstrip("."))


@dataclass
class Detections:
    xyxy: np.ndarray  # (N, 4) float32
    conf: np.ndarray  # (N,)
    cls: np.ndarray  # (N,)
    raw: object = None  # Ultralytics Boxes (what the tracker consumes)
    speed_ms: dict | None = None  # Ultralytics' own preprocess/inference/postprocess split


class Detector:
    def __init__(self, cfg: ModelConfig):
        from ultralytics import YOLO

        self.cfg = cfg
        self.backend = backend_name(cfg.weights)
        self.model = YOLO(cfg.weights, task="detect")
        self._kw = dict(
            imgsz=cfg.imgsz,
            conf=cfg.conf,
            iou=cfg.iou,
            classes=list(cfg.classes) or None,
            device=cfg.device,
            verbose=False,
        )
        if self.backend == "pytorch":
            self._kw["half"] = cfg.half

    def warmup(self, frame: np.ndarray, n: int = 10) -> None:
        for _ in range(n):
            self(frame)

    def __call__(self, frame: np.ndarray) -> Detections:
        r = self.model.predict(frame, **self._kw)[0]
        boxes = r.boxes.cpu().numpy()
        return Detections(boxes.xyxy.astype(np.float32), boxes.conf, boxes.cls, boxes, dict(r.speed))


def _robust_kalman_update() -> None:
    """Make Ultralytics' Kalman update survive a non positive-definite innovation covariance.

    In very dense scenes a lost track's covariance can become numerically indefinite and the
    Cholesky factorisation raises ``LinAlgError``, which would abort the whole stream. On failure the
    covariance is symmetrised and a small jitter added before retrying (identical results otherwise).
    """
    from ultralytics.trackers.utils import kalman_filter as kf

    cls = kf.KalmanFilterXYAH
    if getattr(cls.update, "_edgecount_robust", False):
        return
    orig = cls.update

    def update(self, mean, covariance, measurement):
        try:
            return orig(self, mean, covariance, measurement)
        except np.linalg.LinAlgError:
            cov = 0.5 * (covariance + covariance.T) + np.eye(covariance.shape[0]) * 1e-3
            return orig(self, mean, cov, measurement)

    update._edgecount_robust = True
    cls.update = update


class Tracker:
    """Thin wrapper over Ultralytics' BYTETracker / BOTSORT (no ReID model)."""

    def __init__(self, cfg: TrackerConfig, frame_rate: float = 30.0):
        self.fast = cfg.type == "fastbyte"
        if self.fast:  # vectorised ByteTrack (edgecount.fasttrack), no Ultralytics objects in the loop
            from .fasttrack import FastByteTracker

            defaults = dict(
                track_high_thresh=0.25,
                track_low_thresh=0.1,
                new_track_thresh=0.25,
                track_buffer=30,
                match_thresh=0.8,
                fuse_score=True,
            )  # fmt: skip  (= Ultralytics bytetrack.yaml)
            self._t = FastByteTracker(frame_rate=frame_rate, **{**defaults, **dict(cfg.params)})
            return
        _robust_kalman_update()
        from ultralytics.utils import IterableSimpleNamespace
        from ultralytics.utils.checks import check_yaml

        try:  # Ultralytics >= 8.3.1xx
            from ultralytics.utils import YAML

            load = YAML.load
        except ImportError:  # older releases
            from ultralytics.utils import yaml_load as load

        path = cfg.config or f"{cfg.type}.yaml"
        args = IterableSimpleNamespace(**{**load(check_yaml(path)), **dict(cfg.params)})
        if cfg.type == "botsort":
            from ultralytics.trackers.bot_sort import BOTSORT

            if not cfg.params.get("with_reid"):
                args.with_reid = False
            self._t = BOTSORT(args=args, frame_rate=int(round(frame_rate)))
        else:
            from ultralytics.trackers.byte_tracker import BYTETracker

            self._t = BYTETracker(args=args, frame_rate=int(round(frame_rate)))

    def update(self, det: Detections, frame: np.ndarray) -> np.ndarray:
        """Return (M, 8) rows ``[x1, y1, x2, y2, track_id, score, cls, det_idx]``."""
        if getattr(self, "fast", False):
            return self._t.update(det.xyxy, det.conf, det.cls)
        out = self._t.update(det.raw if det.raw is not None else _EmptyBoxes(), frame)
        out = np.asarray(out, dtype=np.float32)
        out = out.reshape(-1, 8) if out.size else np.zeros((0, 8), np.float32)
        # a degenerate Kalman state (dense crowds) can yield NaN boxes: never pass them downstream
        return out[np.isfinite(out).all(axis=1)]


class _EmptyBoxes:
    """Stand-in with the attributes BYTETracker reads, for frames without detections."""

    conf = np.zeros((0,), np.float32)
    cls = np.zeros((0,), np.float32)
    xywh = np.zeros((0, 4), np.float32)
    xyxy = np.zeros((0, 4), np.float32)

    def __len__(self) -> int:
        return 0

    def __getitem__(self, idx):
        return self


def timed(fn, *args):
    t = time.perf_counter()
    out = fn(*args)
    return out, (time.perf_counter() - t) * 1000.0
