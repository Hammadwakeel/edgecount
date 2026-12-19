"""Delayed tracklet stitching: re-link tracks broken by occlusion before counting.

Online trackers lose identities when people are hidden for longer than their buffer. Counting
can tolerate a few seconds of latency, so EdgeCount keeps a short delay buffer: each frame's
tracks are held for ``delay_frames`` while broken tracklets (one ended, another started shortly
after) are globally re-linked by solving an assignment problem (Hungarian) over a cost that
combines

* motion: distance between the ended tracklet's constant-velocity extrapolation and the new
  tracklet's first position, normalised by the person's box height;
* appearance: cosine distance between tracklet embeddings (optional);
* time: the length of the gap relative to ``max_gap_frames``.

Linked tracklets share a global id, so downstream counting sees one continuous trajectory.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

Point = tuple[float, float]


@dataclass(frozen=True)
class StitchConfig:
    delay_frames: int = 60  # latency budget (2 s at 30 fps)
    max_gap_frames: int = 60  # longest occlusion gap that may be bridged
    motion_gate: float = 2.5  # max extrapolation error, in box heights
    w_motion: float = 1.0
    w_appearance: float = 1.0
    w_time: float = 0.3
    max_cost: float = 1.6
    velocity_window: int = 10  # frames used for the velocity estimate
    min_tracklet_frames: int = 3  # ignore flickering tracklets as link candidates
    # A tracklet is only "ended" once the online tracker can no longer revive it (its lost-track
    # buffer, e.g. ByteTrack track_buffer). Linking earlier lets the old id reappear next to its
    # successor, and the shared global id then jumps between two people and over-counts.
    min_dead_frames: int = 30
    # Skip a link when another candidate (same ended or same new tracklet) is within this cost of the
    # best one: in dense crowds an ambiguous link merges two people. 0 = off.
    ambiguity_margin: float = 0.0


@dataclass
class _Tracklet:
    tid: int
    start: int
    end: int
    pts: deque = field(default_factory=lambda: deque(maxlen=30))  # (frame, x, y)
    height: float = 50.0
    emb: np.ndarray | None = None
    n: int = 0

    def velocity(self, window: int) -> tuple[float, float]:
        pts = list(self.pts)[-window:]
        if len(pts) < 2 or pts[-1][0] == pts[0][0]:
            return 0.0, 0.0
        dt = pts[-1][0] - pts[0][0]
        return (pts[-1][1] - pts[0][1]) / dt, (pts[-1][2] - pts[0][2]) / dt


def _hungarian(cost: np.ndarray) -> list[tuple[int, int]]:
    try:
        from scipy.optimize import linear_sum_assignment

        r, c = linear_sum_assignment(cost)
        return list(zip(r.tolist(), c.tolist()))
    except ImportError:  # greedy fallback
        pairs, used_r, used_c = [], set(), set()
        for idx in np.argsort(cost, axis=None):
            i, j = divmod(int(idx), cost.shape[1])
            if i not in used_r and j not in used_c:
                pairs.append((i, j))
                used_r.add(i)
                used_c.add(j)
        return pairs


class TrackletStitcher:
    """Feed frames in order with :meth:`push`; get delayed, stitched frames back.

    ``push(frame, items)`` takes ``items`` as a list of ``(track_id, point, box_height, embedding|None)``
    and returns a list of ``(frame, [(global_id, point), ...])`` for frames that have left the delay
    buffer (usually one). Call :meth:`flush` at end of stream.
    """

    def __init__(self, cfg: StitchConfig | None = None):
        self.cfg = cfg or StitchConfig()
        self._buf: deque = deque()
        self._tl: dict[int, _Tracklet] = {}
        self._parent: dict[int, int] = {}  # tid -> predecessor tid (union by linking)
        self._has_succ: set[int] = set()
        self.links: list[tuple[int, int, float]] = []  # (old tid, new tid, cost) for diagnostics
        self.revoked = 0

    def gid(self, tid: int) -> int:
        """Global id = root of the predecessor chain."""
        while tid in self._parent:
            tid = self._parent[tid]
        return tid

    def push(self, frame: int, items) -> list[tuple[int, list[tuple[int, Point]]]]:
        for tid, pt, h, emb in items:
            t = self._tl.get(tid)
            if t is None:
                t = self._tl[tid] = _Tracklet(tid, frame, frame)
            if t.tid in self._has_succ and frame - t.end > 1:
                self._revoke(t.tid)  # revived by the tracker after we linked it: undo the link
            t.end = frame
            t.pts.append((frame, float(pt[0]), float(pt[1])))
            t.height = 0.8 * t.height + 0.2 * float(h) if t.n else float(h)
            if emb is not None:
                e = np.asarray(emb, np.float32)
                t.emb = e if t.emb is None else 0.9 * t.emb + 0.1 * e
            t.n += 1
        self._buf.append((frame, [(tid, pt) for tid, pt, _, _ in items]))
        self._link(frame)
        out = []
        while self._buf and frame - self._buf[0][0] >= self.cfg.delay_frames:
            out.append(self._emit(self._buf.popleft()))
        self._gc(frame)
        return out

    def flush(self) -> list[tuple[int, list[tuple[int, Point]]]]:
        out = [self._emit(b) for b in self._buf]
        self._buf.clear()
        return out

    def _emit(self, entry):
        f, items = entry
        return f, [(self.gid(t), p) for t, p in items]

    def _link(self, frame: int) -> None:
        c = self.cfg
        ended = [
            t
            for t in self._tl.values()
            if frame - t.end >= c.min_dead_frames and t.tid not in self._has_succ and t.n >= c.min_tracklet_frames
        ]
        # new tracklets young enough that their first frames are still in the delay buffer
        fresh = [
            t for t in self._tl.values() if t.tid not in self._parent and frame - t.start < c.delay_frames and t.n >= 1
        ]
        if not ended or not fresh:
            return
        big = 1e6
        cost = np.full((len(ended), len(fresh)), big)
        for i, a in enumerate(ended):
            vx, vy = a.velocity(c.velocity_window)
            _, ax, ay = a.pts[-1]
            for j, b in enumerate(fresh):
                gap = b.start - a.end
                if not (0 < gap <= c.max_gap_frames) or self.gid(a.tid) == self.gid(b.tid):
                    continue
                _, bx, by = b.pts[0]
                ex, ey = ax + vx * gap, ay + vy * gap
                m = ((ex - bx) ** 2 + (ey - by) ** 2) ** 0.5 / max(a.height, 1.0)
                if m > c.motion_gate:
                    continue
                app = 0.0
                if a.emb is not None and b.emb is not None:
                    na, nb = np.linalg.norm(a.emb), np.linalg.norm(b.emb)
                    app = 1.0 - float(a.emb @ b.emb / (na * nb)) if na > 0 and nb > 0 else 0.0
                cost[i, j] = c.w_motion * m / c.motion_gate + c.w_appearance * app + c.w_time * gap / c.max_gap_frames
        for i, j in _hungarian(cost):
            if cost[i, j] <= c.max_cost and not self._ambiguous(cost, i, j):
                a, b = ended[i], fresh[j]
                self._parent[b.tid] = a.tid
                self._has_succ.add(a.tid)
                self.links.append((a.tid, b.tid, round(float(cost[i, j]), 3)))

    def _ambiguous(self, cost: np.ndarray, i: int, j: int) -> bool:
        m = self.cfg.ambiguity_margin
        if m <= 0:
            return False
        best = cost[i, j]
        row = np.delete(cost[i], j)
        col = np.delete(cost[:, j], i)
        return bool((row.size and row.min() - best < m) or (col.size and col.min() - best < m))

    def _revoke(self, tid: int) -> None:
        self._has_succ.discard(tid)
        for child in [k for k, v in self._parent.items() if v == tid]:
            del self._parent[child]
        self.revoked += 1

    def _gc(self, frame: int) -> None:
        horizon = self.cfg.max_gap_frames + self.cfg.delay_frames + 1
        for tid in [t for t, tl in self._tl.items() if frame - tl.end > horizon]:
            del self._tl[tid]
