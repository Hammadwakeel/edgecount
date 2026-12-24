"""Returning-person and cross-camera re-identification with OSNet-x0.25 (TensorRT FP16).

Privacy mode (the only mode): the gallery holds 512-d appearance embeddings, timestamps and camera names.
No image, crop or face is stored or sent anywhere; embeddings expire after ``ttl_s`` (time decay) and the
gallery is kept in memory only unless ``persist`` names a file (embeddings only).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class OsnetEmbedder:
    """Crops person boxes from a frame on the GPU (roi_align), embeds them with a static-batch TRT engine."""

    def __init__(self, engine: str | Path):
        import tensorrt as trt
        import torch

        self.torch = torch
        logger = trt.Logger(trt.Logger.WARNING)
        self.engine = trt.Runtime(logger).deserialize_cuda_engine(Path(engine).read_bytes())
        if self.engine is None:
            raise RuntimeError(f"could not load {engine}")
        self.ctx = self.engine.create_execution_context()
        self.batch = int(self.engine.get_tensor_shape("images")[0])
        self.x = torch.empty((self.batch, 3, 256, 128), device="cuda")
        self.y = torch.empty((self.batch, 512), device="cuda")
        self.ctx.set_tensor_address("images", int(self.x.data_ptr()))
        self.ctx.set_tensor_address("features", int(self.y.data_ptr()))
        self.stream = torch.cuda.Stream()
        self.mean = torch.tensor(MEAN, device="cuda").view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device="cuda").view(1, 3, 1, 1)

    def _run(self, x) -> np.ndarray:
        """x: (n, 3, 256, 128) normalised RGB on the GPU -> (n, 512) L2-normalised features."""
        torch = self.torch
        out = []
        for i in range(0, len(x), self.batch):
            chunk = x[i : i + self.batch]
            self.x[: len(chunk)] = chunk
            self.ctx.execute_async_v3(self.stream.cuda_stream)
            self.stream.synchronize()
            out.append(torch.nn.functional.normalize(self.y[: len(chunk)], dim=1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 512), np.float32)

    def embed_boxes(self, frame: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        """frame: HxWx3/4 uint8 BGR(x); boxes: (n, 4) xyxy in frame pixels."""
        import torchvision

        torch = self.torch
        if len(boxes) == 0:
            return np.zeros((0, 512), np.float32)
        with torch.cuda.stream(self.stream):
            t = torch.from_numpy(np.ascontiguousarray(frame)).to("cuda", non_blocking=True)[..., :3]
            img = t.permute(2, 0, 1).flip(0).unsqueeze(0).float().div_(255.0)
            b = torch.as_tensor(np.asarray(boxes, np.float32), device="cuda")
            rois = torch.cat([torch.zeros((len(b), 1), device="cuda"), b], dim=1)
            crops = torchvision.ops.roi_align(img, rois, output_size=(256, 128), spatial_scale=1.0, aligned=True)
            crops = (crops - self.mean) / self.std
        return self._run(crops)

    def embed_images(self, images: list[np.ndarray]) -> np.ndarray:
        """Whole images (already person crops, BGR uint8) resized to 256x128."""
        torch = self.torch
        F = torch.nn.functional
        with torch.cuda.stream(self.stream):
            xs = []
            for im in images:
                t = torch.from_numpy(np.ascontiguousarray(im)).to("cuda")[..., :3]
                t = t.permute(2, 0, 1).flip(0).unsqueeze(0).float().div_(255.0)
                xs.append(F.interpolate(t, size=(256, 128), mode="bilinear", align_corners=False))
            x = (torch.cat(xs) - self.mean) / self.std
        return self._run(x)


@dataclass
class Visitor:
    vid: int
    emb: np.ndarray
    first_seen: float
    last_seen: float
    last_camera: str
    visits: int = 1
    cameras: set = field(default_factory=set)


@dataclass
class _TrackRef:
    samples: list = field(default_factory=list)
    seen: int = 0
    visitor: int | None = None
    returning: bool = False
    last_frame_t: float = 0.0


class ReIdService:
    """Per-camera counting identities -> visitors. A visitor seen again after ``min_gap_s`` (same camera) or on
    another camera is reported as a returning person. Matching: cosine similarity >= ``threshold`` (chosen on
    Market-1501 *train* identities, see scripts/reid/eval_market.py), against visitors not currently visible on
    the same camera; best match wins."""

    def __init__(
        self,
        engine: str,
        threshold: float = 0.693,  # frozen: 1% false-match rate on Market-1501 train pairs (MSMT17 model)
        ttl_s: float = 8 * 3600.0,
        min_gap_s: float = 5.0,
        min_box_h: int = 64,
        sample_at: tuple[int, ...] = (3, 8, 15),
        max_crops_per_step: int = 16,
        track_timeout_s: float = 2.0,
        persist: str | None = None,
        embedder=None,
    ):
        self.emb = embedder if embedder is not None else OsnetEmbedder(engine)
        self.threshold, self.ttl_s, self.min_gap_s = threshold, ttl_s, min_gap_s
        self.min_box_h, self.sample_at, self.max_crops = min_box_h, set(sample_at), max_crops_per_step
        self.decide_at = max(sample_at)
        self.track_timeout_s = track_timeout_s
        self.gallery: dict[int, Visitor] = {}
        self.tracks: dict[tuple[str, int], _TrackRef] = {}
        self.next_vid = 1
        self.n_returning = 0
        self.n_cross = 0
        self.embed_ms: list[float] = []
        self.persist = Path(persist) if persist else None

    # ------------------------------------------------------------------
    def _match(self, e: np.ndarray, camera: str, now: float) -> tuple[int | None, float]:
        active_here = {r.visitor for (c, _), r in self.tracks.items() if c == camera and r.visitor is not None}
        best, best_sim = None, -1.0
        for v in self.gallery.values():
            if v.vid in active_here:
                continue
            sim = float(e @ v.emb)
            if sim > best_sim:
                best, best_sim = v.vid, sim
        return (best, best_sim) if best_sim >= self.threshold else (None, best_sim)

    def on_step(self, cam, frame: np.ndarray, events: list[dict]) -> list[dict]:
        """Called after each counting step of ``cam``; returns ``events`` plus returning-person events."""
        now = time.time()
        name = cam.cfg.name
        if cam.last is None or (cam.mode or "body") != "body":
            return events  # appearance needs whole-body boxes; head-mode (dense) cameras are not re-identified
        res = cam.last[1]
        h_img, w_img = frame.shape[:2]
        want, keys = [], []
        for ident, row in res.body_boxes:
            key = (name, int(ident))
            ref = self.tracks.setdefault(key, _TrackRef())
            ref.seen += 1
            ref.last_frame_t = now
            x1, y1, x2, y2 = (float(v) for v in row[:4])
            ok = (y2 - y1) >= self.min_box_h and x1 > 2 and y1 > 2 and x2 < w_img - 2 and y2 < h_img - 2
            if ok and ref.seen in self.sample_at and len(want) < self.max_crops:
                want.append((x1, y1, x2, y2))
                keys.append(key)
        if want:
            t0 = time.perf_counter()
            embs = self.emb.embed_boxes(frame, np.asarray(want))
            self.embed_ms.append((time.perf_counter() - t0) * 1e3)
            for key, e in zip(keys, embs):
                ref = self.tracks[key]
                ref.samples.append(e)
                if ref.visitor is None and (ref.seen >= self.decide_at or len(ref.samples) >= len(self.sample_at)):
                    ev = self._assign(key, ref, name, now)
                    if ev:
                        events = [*events, ev]
        self._expire(now)
        return events

    def _assign(self, key, ref: _TrackRef, camera: str, now: float) -> dict | None:
        e = np.mean(ref.samples, axis=0)
        e /= np.linalg.norm(e) + 1e-9
        vid, sim = self._match(e, camera, now)
        if vid is None:
            vid = self.next_vid
            self.next_vid += 1
            self.gallery[vid] = Visitor(vid, e, now, now, camera, cameras={camera})
            ref.visitor = vid
            return None
        v = self.gallery[vid]
        gap = now - v.last_seen
        ref.visitor = vid
        cross = camera != v.last_camera
        if not cross and gap < self.min_gap_s:
            return None  # same person, a track fragment, not a return
        ref.returning = True
        self.n_returning += 1
        self.n_cross += int(cross)
        ev = {
            "t": now, "type": "returning", "camera": camera, "track_id": key[1], "visitor": vid,
            "last_camera": v.last_camera, "gap_s": round(gap, 1), "similarity": round(sim, 3), "cross_camera": cross,
        }  # fmt: skip
        v.visits += 1
        v.last_camera = camera
        v.cameras.add(camera)
        v.emb = v.emb * 0.7 + e * 0.3
        v.emb /= np.linalg.norm(v.emb) + 1e-9
        v.last_seen = now
        return ev

    def _expire(self, now: float) -> None:
        for key in [k for k, r in self.tracks.items() if now - r.last_frame_t > self.track_timeout_s]:
            ref = self.tracks.pop(key)
            if ref.visitor is not None and ref.visitor in self.gallery:
                v = self.gallery[ref.visitor]
                v.last_seen = max(v.last_seen, ref.last_frame_t)
                v.last_camera = key[0]
        for vid in [v.vid for v in self.gallery.values() if now - v.last_seen > self.ttl_s]:
            del self.gallery[vid]

    # ------------------------------------------------------------------
    def label(self, camera: str, tid: int) -> str | None:
        """Overlay tag for a track on ``camera`` (body tracks: track id; stitched ids may differ slightly)."""
        ref = self.tracks.get((camera, int(tid)))
        if ref is None or ref.visitor is None:
            return None
        return f"returning #{ref.visitor}" if ref.returning else f"visitor #{ref.visitor}"

    def stats(self) -> dict:
        return {
            "gallery_size": len(self.gallery),
            "returning_events": self.n_returning,
            "cross_camera_events": self.n_cross,
            "embed_ms_p50": round(float(np.median(self.embed_ms[-500:])), 2) if self.embed_ms else None,
            "threshold": self.threshold,
            "ttl_s": self.ttl_s,
            "stores_images": False,
        }

    def save(self) -> None:
        if self.persist is None:
            return
        vids = sorted(self.gallery)
        np.savez(
            self.persist,
            vid=np.array(vids, np.int64),
            emb=np.stack([self.gallery[v].emb for v in vids]) if vids else np.zeros((0, 512), np.float32),
            last_seen=np.array([self.gallery[v].last_seen for v in vids]),
        )
