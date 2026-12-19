"""Directional line-crossing counter (pure numpy, no GPU needed).

Direction convention (image coordinates, y grows downwards): stand on ``p1`` and look
towards ``p2``. Moving from the LEFT side of the line to the RIGHT side is ``in``;
right to left is ``out``. For a horizontal line drawn left-to-right (p1 left, p2 right)
``in`` therefore means walking DOWN the image. Set ``invert: true`` to swap.

A crossing is counted when a track's anchor point changes side *and* the movement
segment intersects the finite line segment, so people walking around the end of the
line are not counted. ``hysteresis_px`` makes the anchor travel at least that far past
the line before the side flips, which suppresses jitter double counts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from .config import LineConfig

Point = tuple[float, float]


def side_of_line(p1: Point, p2: Point, pt: Point) -> float:
    """Signed distance (px) of ``pt`` from the infinite line p1->p2; >0 is the right side."""
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    norm = (dx * dx + dy * dy) ** 0.5
    return (dx * (pt[1] - p1[1]) - dy * (pt[0] - p1[0])) / norm


def _orient(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a: Point, b: Point, c: Point) -> bool:
    """c is collinear with a-b: is it within the bounding box of a-b?"""
    return min(a[0], b[0]) <= c[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= c[1] <= max(a[1], b[1])


def segments_intersect(a1: Point, a2: Point, b1: Point, b2: Point) -> bool:
    """True if segment a1-a2 intersects segment b1-b2 (touching counts)."""
    d1, d2 = _orient(b1, b2, a1), _orient(b1, b2, a2)
    d3, d4 = _orient(a1, a2, b1), _orient(a1, a2, b2)
    if ((d1 > 0 > d2) or (d1 < 0 < d2)) and ((d3 > 0 > d4) or (d3 < 0 < d4)):
        return True
    return (
        (d1 == 0 and _on_segment(b1, b2, a1))
        or (d2 == 0 and _on_segment(b1, b2, a2))
        or (d3 == 0 and _on_segment(a1, a2, b1))
        or (d4 == 0 and _on_segment(a1, a2, b2))
    )


@dataclass
class CrossingEvent:
    line: str
    track_id: int
    direction: str  # "in" | "out"
    frame: int
    point: Point
    count_in: int = 0  # line totals right after this event
    count_out: int = 0


@dataclass
class _TrackState:
    side: int  # -1 left, +1 right
    point: Point  # last point at which the side was established
    last_frame: int
    seen: Point = (0.0, 0.0)  # last observed point (for fragment linking)
    last_count_frame: int = -(10**9)
    counted: bool = False
    armed: bool = True  # see LineConfig.rearm_px


@dataclass
class LineCounter:
    """Counts in/out crossings of one line by tracked objects."""

    line: LineConfig
    max_age_frames: int = 90  # forget tracks unseen for this many frames
    count_in: int = 0
    count_out: int = 0
    _tracks: dict[int, _TrackState] = field(default_factory=dict, repr=False)

    @property
    def net(self) -> int:
        return self.count_in - self.count_out

    def _link(self, frame: int, pt: Point, current: set[int]) -> _TrackState | None:
        """Hand the state of a recently lost track to a new track id born close to where it vanished.

        Covers ID switches during occlusion: without it, a person whose track restarts past the line
        is never counted. Enabled when ``line.link_radius_px`` > 0.
        """
        r, gap = self.line.link_radius_px, self.line.link_max_gap_frames
        best, best_d = None, r
        for tid, st in self._tracks.items():
            if tid in current or not (0 < frame - st.last_frame <= gap):
                continue
            dist = ((st.seen[0] - pt[0]) ** 2 + (st.seen[1] - pt[1]) ** 2) ** 0.5
            if dist <= best_d:
                best, best_d = tid, dist
        return self._tracks.pop(best) if best is not None else None

    def update(self, frame: int, tracks: Iterable[tuple[int, Point]]) -> list[CrossingEvent]:
        """Feed this frame's ``(track_id, anchor_point)`` pairs; return new crossing events."""
        events: list[CrossingEvent] = []
        p1, p2, h = self.line.p1, self.line.p2, self.line.hysteresis_px
        tracks = list(tracks)
        current = {int(t) for t, _ in tracks}
        for tid, pt in tracks:
            st = self._tracks.get(tid)
            if st is None and self.line.link_radius_px > 0:
                st = self._link(frame, pt, current)
                if st is not None:
                    self._tracks[tid] = st
            if st is not None:
                st.seen = pt
            d = side_of_line(p1, p2, pt)
            if st is not None and not st.armed and abs(d) >= self.line.rearm_px:
                st.armed = True
            if abs(d) <= h or d == 0.0:
                # inside the dead band: keep the previous side, only refresh age
                if st is not None:
                    st.last_frame = frame
                continue
            side = 1 if d > 0 else -1
            if st is None:
                self._tracks[tid] = _TrackState(side, pt, frame, pt)
                continue
            cooled = frame - st.last_count_frame >= self.line.cooldown_frames
            again = self.line.count_once and st.counted
            ok = cooled and st.armed and not again
            if side != st.side and segments_intersect(st.point, pt, p1, p2) and ok:
                st.last_count_frame = frame
                st.counted = True
                st.armed = self.line.rearm_px <= 0
                direction = "in" if side == 1 else "out"
                if self.line.invert:
                    direction = "out" if direction == "in" else "in"
                if direction == "in":
                    self.count_in += 1
                else:
                    self.count_out += 1
                events.append(
                    CrossingEvent(self.line.name, int(tid), direction, frame, pt, self.count_in, self.count_out)
                )
            # also re-anchor when the side changed outside the segment (walked around the end)
            st.side, st.point, st.last_frame = side, pt, frame
        self._expire(frame)
        return events

    def _expire(self, frame: int) -> None:
        stale = [t for t, s in self._tracks.items() if frame - s.last_frame > self.max_age_frames]
        for t in stale:
            del self._tracks[t]

    def reset(self) -> None:
        self.count_in = self.count_out = 0
        self._tracks.clear()


def anchor_point(box_xyxy: Iterable[float], mode: str = "bottom") -> Point:
    """Anchor of a box: bottom-centre (feet) or centre."""
    x1, y1, x2, y2 = (float(v) for v in box_xyxy)
    cx = (x1 + x2) / 2.0
    if mode == "head":  # approximate head centre of a full-body box (about 1/15 of its height)
        return (cx, y1 + (y2 - y1) / 15.0)
    return (cx, y2) if mode == "bottom" else (cx, (y1 + y2) / 2.0)
