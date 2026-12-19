"""Occupancy heatmap and zone dwell accounting (numpy core; OpenCV only for rendering)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from .config import ZoneConfig

Point = tuple[float, float]


class HeatmapAccumulator:
    """Accumulates person-frames on a coarse grid (``cell`` px per grid cell).

    Each call to :meth:`add` adds 1 to the cell containing each anchor point, so a cell's
    value is the number of person-frames observed there. ``decay`` < 1 turns it into an
    exponentially weighted "recent activity" map instead of an all-time map.
    """

    def __init__(self, width: int, height: int, cell: int = 8, decay: float = 1.0):
        if width <= 0 or height <= 0 or cell <= 0:
            raise ValueError("width, height and cell must be positive")
        if not (0.0 < decay <= 1.0):
            raise ValueError("decay must be in (0, 1]")
        self.width, self.height, self.cell, self.decay = width, height, cell, decay
        self.grid = np.zeros(((height + cell - 1) // cell, (width + cell - 1) // cell), np.float32)
        self.frames = 0

    def add(self, points: Iterable[Point]) -> None:
        if self.decay < 1.0:
            self.grid *= self.decay
        self.frames += 1
        pts = np.asarray(list(points), dtype=np.float64).reshape(-1, 2)
        if pts.size == 0:
            return
        x = np.clip((pts[:, 0] // self.cell).astype(np.int64), 0, self.grid.shape[1] - 1)
        y = np.clip((pts[:, 1] // self.cell).astype(np.int64), 0, self.grid.shape[0] - 1)
        inside = (pts[:, 0] >= 0) & (pts[:, 0] < self.width) & (pts[:, 1] >= 0) & (pts[:, 1] < self.height)
        np.add.at(self.grid, (y[inside], x[inside]), 1.0)

    def normalized(self) -> np.ndarray:
        """Grid scaled to [0, 1] (all zeros if nothing was observed)."""
        m = float(self.grid.max())
        return self.grid / m if m > 0 else np.zeros_like(self.grid)

    def hottest_cells(self, k: int = 5) -> list[tuple[int, int, float]]:
        """Top-k cells as (x_px, y_px, value) using the cell centre in image pixels."""
        flat = self.grid.ravel()
        k = min(k, int((flat > 0).sum()))
        if k == 0:
            return []
        idx = np.argpartition(-flat, k - 1)[:k]
        idx = idx[np.argsort(-flat[idx])]
        rows, cols = np.unravel_index(idx, self.grid.shape)
        c = self.cell
        return [(int(cc * c + c // 2), int(r * c + c // 2), float(flat[i])) for r, cc, i in zip(rows, cols, idx)]

    def render(self, blur_px: int = 31) -> np.ndarray:
        """BGR uint8 colour map at full frame size (requires OpenCV)."""
        colour, _ = self._render_small(blur_px)
        import cv2

        return cv2.resize(colour, (self.width, self.height), interpolation=cv2.INTER_LINEAR)

    def _render_small(self, blur_px: int, scale: int = 4) -> tuple[np.ndarray, np.ndarray]:
        """Colour map and alpha mask at 1/``scale`` of the frame size (cheap to blur)."""
        import cv2

        sw, sh = max(1, self.width // scale), max(1, self.height // scale)
        norm = cv2.resize(self.normalized(), (sw, sh), interpolation=cv2.INTER_LINEAR)
        k = max(3, (blur_px // scale) | 1)
        smooth = cv2.GaussianBlur(norm, (k, k), 0)
        m = float(smooth.max())
        if m > 0:
            smooth = np.sqrt(smooth / m)  # gamma 0.5: moderate activity shows as green/yellow, not dark blue
        colour = cv2.applyColorMap((smooth * 255).astype(np.uint8), cv2.COLORMAP_JET)
        mask = cv2.GaussianBlur((norm > 0.02).astype(np.float32), (k, k), 0)
        return colour, np.clip(mask, 0.0, 1.0)

    def overlay(self, frame: np.ndarray, alpha: float = 0.55, blur_px: int = 31, refresh_frames: int = 1) -> np.ndarray:
        """Blend the heatmap over ``frame`` where there is activity.

        The colour map is rendered at 1/4 resolution and cached for ``refresh_frames`` calls,
        which keeps annotation cheap at 1080p on an embedded CPU.
        """
        import cv2

        if self.grid.max() <= 0:
            return frame.copy()
        cache = getattr(self, "_ov_cache", None)
        if cache is None or self.frames - cache[0] >= refresh_frames or cache[1].shape[:2] != frame.shape[:2]:
            colour, mask = self._render_small(blur_px)
            size = (frame.shape[1], frame.shape[0])
            colour = cv2.resize(colour, size, interpolation=cv2.INTER_LINEAR)
            w2 = cv2.resize(mask, size, interpolation=cv2.INTER_LINEAR) * alpha
            cache = (self.frames, colour, (1.0 - w2).astype(np.float32), w2.astype(np.float32))
            self._ov_cache = cache
        _, colour, w1, w2 = cache
        return cv2.blendLinear(frame, colour, w1, w2)


def point_in_polygon(pt: Point, polygon: Iterable[Point]) -> bool:
    """Even-odd ray casting test."""
    x, y = pt
    poly = list(polygon)
    inside = False
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y):
            x_cross = xi + (y - yi) * (xj - xi) / (yj - yi)
            if x < x_cross:
                inside = not inside
        j = i
    return inside


@dataclass
class ZoneEvent:
    zone: str
    track_id: int
    event: str  # "enter" | "exit"
    frame: int
    dwell_s: float = 0.0


@dataclass
class ZoneMonitor:
    """Tracks occupancy and per-visit dwell time for one polygon zone."""

    zone: ZoneConfig
    fps: float
    max_age_frames: int = 30  # a track unseen this long is treated as having left
    visits: int = 0
    dwell_total_s: float = 0.0
    _inside: dict[int, tuple[int, int]] = field(default_factory=dict, repr=False)  # tid -> (enter, last_seen)

    @property
    def occupancy(self) -> int:
        return len(self._inside)

    @property
    def mean_dwell_s(self) -> float:
        return self.dwell_total_s / self.visits if self.visits else 0.0

    def update(self, frame: int, tracks: Iterable[tuple[int, Point]]) -> list[ZoneEvent]:
        events: list[ZoneEvent] = []
        seen: set[int] = set()
        for tid, pt in tracks:
            tid = int(tid)
            seen.add(tid)
            inside = point_in_polygon(pt, self.zone.polygon)
            if inside and tid not in self._inside:
                self._inside[tid] = (frame, frame)
                events.append(ZoneEvent(self.zone.name, tid, "enter", frame))
            elif inside:
                self._inside[tid] = (self._inside[tid][0], frame)
            elif tid in self._inside:
                events.append(self._close(tid, frame))
        for tid, (_, last) in list(self._inside.items()):
            if tid not in seen and frame - last > self.max_age_frames:
                events.append(self._close(tid, last))
        return events

    def flush(self, frame: int) -> list[ZoneEvent]:
        """Close all open visits (end of stream)."""
        return [self._close(t, frame) for t in list(self._inside)]

    def _close(self, tid: int, frame: int) -> ZoneEvent:
        enter, _ = self._inside.pop(tid)
        dwell = max(0, frame - enter) / self.fps
        self.visits += 1
        self.dwell_total_s += dwell
        return ZoneEvent(self.zone.name, tid, "exit", frame, round(dwell, 3))
