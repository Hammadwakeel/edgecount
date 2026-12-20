"""Post-detection counting chain, shared by the live pipeline and the offline tuner.

    detections --> tracker (ByteTrack / BoT-SORT) --> [head mode: head<->body association,
    virtual foot] --> [tracklet stitcher, delayed] --> line counters + zones

``mode: fused`` tracks bodies and heads with two trackers and binds them into one identity
(:class:`edgecount.fusion.FusedIdentity`). An optional appearance-gated relinker
(:class:`edgecount.fusion.Relinker`) runs before stitching and counting in every mode.

``mode: body`` tracks person boxes and counts their bottom-centre (classic). ``mode: head`` tracks
head boxes (class ``head_class``) from a person+head detector, associates bodies for a foot point
and appearance, and counts the virtual foot point (see :mod:`edgecount.heads`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import LineConfig, TrackerConfig
from .counter import CrossingEvent, LineCounter, anchor_point
from .detector import Detections
from .fusion import FusedIdentity, RelinkConfig, Relinker
from .heads import associate_heads, virtual_foot
from .stitcher import StitchConfig, TrackletStitcher


@dataclass(frozen=True)
class EngineConfig:
    mode: str = "body"  # "body" | "head" | "fused"
    person_class: int = 0
    head_class: int = 1
    anchor: str = "bottom"  # body: "bottom" | "center" | "head"; head / fused: "foot" | "head"
    body_heads: float = 6.5
    stitch: StitchConfig | None = None  # None = count online tracks directly
    use_appearance: bool = True
    relink: RelinkConfig | None = None
    bind_votes: int = 3  # fused mode: frames of consistent head-body association before binding
    tracker: TrackerConfig = field(default_factory=TrackerConfig)


class DetBoxes:
    """Minimal stand-in for Ultralytics ``Boxes`` (what its trackers read)."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray):
        self.xyxy = np.asarray(xyxy, np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, np.float32).reshape(-1)
        self.cls = np.asarray(cls, np.float32).reshape(-1)
        wh = self.xyxy[:, 2:] - self.xyxy[:, :2]
        self.xywh = np.concatenate([self.xyxy[:, :2] + wh / 2, wh], axis=1)
        self.data = np.concatenate([self.xyxy, self.conf[:, None], self.cls[:, None]], axis=1)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, idx):
        return DetBoxes(self.xyxy[idx], self.conf[idx], self.cls[idx])


@dataclass
class StepResult:
    tracks: np.ndarray  # (M, 8) tracker output for drawing: x1 y1 x2 y2 id score cls idx
    anchors: list  # [(track_id, point)] for this frame (undelayed)
    events: list  # [(frame, CrossingEvent)] emitted this step (possibly for a delayed frame)
    body_boxes: list = field(default_factory=list)  # [(identity, row)] person boxes under counting ids


class CountingEngine:
    def __init__(self, cfg: EngineConfig, lines: tuple[LineConfig, ...], fps: float, frame_rate_tracker: float = 0):
        from .detector import Tracker

        self.cfg = cfg
        self.tracker = Tracker(cfg.tracker, frame_rate=frame_rate_tracker or fps)
        self.head_tracker = Tracker(cfg.tracker, frame_rate=frame_rate_tracker or fps) if cfg.mode == "fused" else None
        self.fusion = FusedIdentity(cfg.bind_votes, cfg.body_heads, cfg.anchor) if cfg.mode == "fused" else None
        self.relinker = Relinker(cfg.relink) if cfg.relink else None
        self.counters = [LineCounter(ln, max_age_frames=int(fps * 3)) for ln in lines]
        self.stitcher = TrackletStitcher(cfg.stitch) if cfg.stitch else None

    def step(self, frame_idx: int, xyxy, conf, cls, frame=None, emb=None) -> StepResult:
        """Process one frame of detections. ``emb`` (optional) holds one embedding per detection."""
        c = self.cfg
        xyxy = np.asarray(xyxy, np.float32).reshape(-1, 4)
        conf = np.asarray(conf, np.float32).reshape(-1)
        cls = np.asarray(cls).reshape(-1)
        track_cls = c.head_class if c.mode == "head" else c.person_class
        sel = cls == track_cls
        sel_idx = np.flatnonzero(sel)
        tracks = self._track(self.tracker, xyxy[sel], conf[sel], frame)
        if c.mode == "fused":
            hsel = cls == c.head_class
            htracks = self._track(self.head_tracker, xyxy[hsel], conf[hsel], frame)
            bemb = None
            if emb is not None and c.use_appearance:
                bemb = [emb[sel_idx[int(r[7])]] if int(r[7]) < len(sel_idx) else None for r in tracks]
            items = self.fusion.update(tracks, htracks, bemb)
            bb = list(self.fusion.body_boxes.items())
            return self._count(frame_idx, np.concatenate([tracks, htracks]), items, bb)

        body_of = None
        if c.mode == "head":
            bodies = xyxy[cls == c.person_class]
            body_idx = np.flatnonzero(cls == c.person_class)
            body_of = associate_heads(tracks[:, :4], bodies) if len(tracks) else np.zeros(0, int)
        items, anchors = [], []
        for k, row in enumerate(tracks):
            tid = int(row[4])
            if c.mode == "head":
                b = body_of[k]
                body = bodies[b] if b >= 0 else None
                pt = (
                    virtual_foot(row[:4], body, c.body_heads) if c.anchor == "foot" else anchor_point(row[:4], "center")
                )
                h = float(row[3] - row[1]) * (c.body_heads + 1)
                e = emb[body_idx[b]] if (emb is not None and b >= 0 and c.use_appearance) else None
            else:
                pt = anchor_point(row[:4], c.anchor)
                h = float(row[3] - row[1])
                det_i = int(row[7])
                e = emb[sel_idx[det_i]] if (emb is not None and c.use_appearance and det_i < len(sel_idx)) else None
            anchors.append((tid, pt))
            items.append((tid, pt, h, e))
        bb = [(int(r[4]), r) for r in tracks] if c.mode == "body" else []
        return self._count(frame_idx, tracks, items, bb)

    @staticmethod
    def _track(tracker, xyxy, conf, frame) -> np.ndarray:
        zeros = np.zeros(len(conf), np.float32)
        det = Detections(xyxy, conf, zeros, DetBoxes(xyxy, conf, zeros))
        return np.asarray(tracker.update(det, frame), np.float32).reshape(-1, 8)

    def _count(self, frame_idx: int, tracks: np.ndarray, items: list, body_boxes: list) -> StepResult:
        if self.relinker is not None:
            items = self.relinker.process(frame_idx, items)
            body_boxes = [(self.relinker.canon(i), r) for i, r in body_boxes]
        anchors = [(tid, pt) for tid, pt, _, _ in items]
        events: list[tuple[int, CrossingEvent]] = []
        if self.stitcher is None:
            batches = [(frame_idx, anchors)]
        else:
            batches = self.stitcher.push(frame_idx, items)
        for f, its in batches:
            for lc in self.counters:
                events += [(f, ev) for ev in lc.update(f, its)]
        return StepResult(tracks, anchors, events, body_boxes)

    def finish(self) -> list[tuple[int, CrossingEvent]]:
        events: list[tuple[int, CrossingEvent]] = []
        if self.stitcher is not None:
            for f, its in self.stitcher.flush():
                for lc in self.counters:
                    events += [(f, ev) for ev in lc.update(f, its)]
        return events
