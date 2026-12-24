"""Vectorised ByteTrack: same association logic as Ultralytics' BYTETracker, with array state.

Ultralytics keeps one Python ``STrack`` object per track and runs the Kalman update per object, which costs
16-42 ms per frame on an Orin Nano CPU once a crowded scene has a few hundred boxes (heads + bodies, low
thresholds). Here all tracks live in NumPy arrays and the Kalman predict/update run batched.

Algorithm (Zhang et al., ByteTrack, ECCV 2022, as implemented by Ultralytics 8.3):
1. split detections into high (>= track_high_thresh) and low (track_low_thresh .. high) score sets;
2. predict every tracked and lost track (constant velocity Kalman filter on x, y, aspect, height);
3. match tracked + lost tracks to high detections on IoU x score (``match_thresh``);
4. match the remaining *tracked* tracks to low detections on IoU (0.5); unmatched tracked tracks become lost;
5. match unconfirmed (one-frame-old) tracks to the remaining high detections (0.7); drop the rest;
6. start tracks from remaining high detections with score >= ``new_track_thresh``;
7. drop lost tracks older than ``track_buffer`` (scaled by frame rate / 30) and lost duplicates of tracked ones.
"""

from __future__ import annotations

import numpy as np

_WP, _WV = 1.0 / 20, 1.0 / 160  # Kalman noise weights (position, velocity), as in Ultralytics
_F = np.eye(8)
_F[:4, 4:] = np.eye(4)
_H = np.eye(4, 8)

TRACKED, LOST, REMOVED = 1, 2, 3


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU in float32 with eps 1e-7, exactly as Ultralytics' iou_distance (near-ties decide dense scenes)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    a = np.ascontiguousarray(a, np.float32)
    b = np.ascontiguousarray(b, np.float32)
    inter = (np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])).clip(0) * (
        np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
    ).clip(0)
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    area = area[None, :] + ((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))[:, None] - inter
    return inter / (area + 1e-7)


def _assign(cost: np.ndarray, thresh: float):
    if cost.size == 0:
        return np.empty((0, 2), int), np.arange(cost.shape[0]), np.arange(cost.shape[1])
    import lap

    _, x, y = lap.lapjv(cost, extend_cost=True, cost_limit=thresh)
    m = np.array([[i, j] for i, j in enumerate(x) if j >= 0], int).reshape(-1, 2)
    return m, np.flatnonzero(x < 0), np.flatnonzero(y < 0)


def _xyah(xyxy: np.ndarray) -> np.ndarray:
    w, h = xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1]
    return np.stack([xyxy[:, 0] + w / 2, xyxy[:, 1] + h / 2, w / np.maximum(h, 1e-6), h], axis=1)


def _xyxy(mean: np.ndarray) -> np.ndarray:
    x, y, a, h = mean[:, 0], mean[:, 1], mean[:, 2], mean[:, 3]
    w = a * h
    return np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], axis=1)


class FastByteTracker:
    def __init__(
        self,
        frame_rate: float = 30.0,
        track_high_thresh: float = 0.25,
        track_low_thresh: float = 0.1,
        new_track_thresh: float = 0.25,
        track_buffer: int = 30,
        match_thresh: float = 0.8,
        fuse_score: bool = True,
        **_ignored,
    ):
        self.high, self.low, self.new = track_high_thresh, track_low_thresh, new_track_thresh
        self.match_thresh, self.fuse = match_thresh, fuse_score
        self.max_lost = int(frame_rate / 30.0 * track_buffer)
        self.frame = 0
        self.next_id = 1
        self.removed_ids: list[int] = []  # Ultralytics' removed_stracks (ids), clipped the same way
        n = 0
        self.mean = np.zeros((n, 8))
        self.cov = np.zeros((n, 8, 8))
        self.ids = np.zeros(n, int)
        self.state = np.zeros(n, int)
        self.activated = np.zeros(n, bool)
        self.score = np.zeros(n)
        self.cls = np.zeros(n)
        self.start = np.zeros(n, int)
        self.end = np.zeros(n, int)
        self.det_idx = np.zeros(n, int)

    # ---------------- Kalman (batched) ----------------
    def _predict(self, idx: np.ndarray) -> None:
        if len(idx) == 0:
            return
        m = self.mean[idx]
        m[self.state[idx] != TRACKED, 7] = 0.0  # lost tracks: no height velocity (as Ultralytics)
        h = m[:, 3]
        std = np.stack(
            [_WP * h, _WP * h, np.full_like(h, 1e-2), _WP * h, _WV * h, _WV * h, np.full_like(h, 1e-5), _WV * h], 1
        )
        q = np.zeros((len(idx), 8, 8))
        q[:, np.arange(8), np.arange(8)] = std**2
        self.mean[idx] = m @ _F.T
        self.cov[idx] = _F @ self.cov[idx] @ _F.T + q

    def _update(self, idx: np.ndarray, z: np.ndarray) -> None:
        if len(idx) == 0:
            return
        m, p = self.mean[idx], self.cov[idx]
        h = m[:, 3]
        r = np.zeros((len(idx), 4, 4))
        r[:, np.arange(4), np.arange(4)] = np.stack([_WP * h, _WP * h, np.full_like(h, 1e-1), _WP * h], 1) ** 2
        s = _H @ p @ _H.T + r  # (n, 4, 4)
        ph = p @ _H.T  # (n, 8, 4)
        try:
            k = np.linalg.solve(s, ph.transpose(0, 2, 1)).transpose(0, 2, 1)  # (n, 8, 4)
        except np.linalg.LinAlgError:
            k = ph @ np.linalg.pinv(s)
        innov = z - m[:, :4]
        self.mean[idx] = m + np.einsum("nij,nj->ni", k, innov)
        self.cov[idx] = p - k @ s @ k.transpose(0, 2, 1)

    def _new(self, xyxy, score, cls, det_idx, activated: bool) -> None:
        n = len(xyxy)
        if n == 0:
            return
        z = _xyah(xyxy)
        h = z[:, 3]
        mean = np.concatenate([z, np.zeros((n, 4))], axis=1)
        std = np.stack([2 * _WP * h, 2 * _WP * h, np.full_like(h, 1e-2), 2 * _WP * h,
                        10 * _WV * h, 10 * _WV * h, np.full_like(h, 1e-5), 10 * _WV * h], 1)  # fmt: skip
        cov = np.zeros((n, 8, 8))
        cov[:, np.arange(8), np.arange(8)] = std**2
        ids = np.arange(self.next_id, self.next_id + n)
        self.next_id += n
        self.mean = np.concatenate([self.mean, mean])
        self.cov = np.concatenate([self.cov, cov])
        self.ids = np.concatenate([self.ids, ids])
        self.state = np.concatenate([self.state, np.full(n, TRACKED)])
        self.activated = np.concatenate([self.activated, np.full(n, activated)])
        self.score = np.concatenate([self.score, score])
        self.cls = np.concatenate([self.cls, cls])
        self.start = np.concatenate([self.start, np.full(n, self.frame)])
        self.end = np.concatenate([self.end, np.full(n, self.frame)])
        self.det_idx = np.concatenate([self.det_idx, det_idx])

    def _keep(self, mask: np.ndarray) -> None:
        for name in ("mean", "cov", "ids", "state", "activated", "score", "cls", "start", "end", "det_idx"):
            setattr(self, name, getattr(self, name)[mask])

    def _set(self, tr: np.ndarray, dets: np.ndarray, xyxy, score, cls) -> None:
        """Matched tracks ``tr`` take detections ``dets`` (Kalman update, re-activation)."""
        if len(tr) == 0:
            return
        self._update(tr, _xyah(xyxy[dets]))
        self.state[tr] = TRACKED
        self.activated[tr] = True
        self.score[tr], self.cls[tr], self.det_idx[tr] = score[dets], cls[dets], dets
        self.end[tr] = self.frame

    # ---------------- main step ----------------
    def update(self, xyxy: np.ndarray, score: np.ndarray, cls: np.ndarray | None = None) -> np.ndarray:
        """Return (M, 8) rows ``[x1, y1, x2, y2, track_id, score, cls, det_idx]`` of active tracks."""
        self.frame += 1
        xyxy = np.asarray(xyxy, np.float64).reshape(-1, 4)
        score = np.asarray(score, np.float64).reshape(-1)
        cls = np.zeros(len(score)) if cls is None else np.asarray(cls, np.float64).reshape(-1)
        all_idx = np.arange(len(score))
        hi = all_idx[score >= self.high]
        lo = all_idx[(score > self.low) & (score < self.high)]

        was_lost = self.state >= LOST  # Ultralytics' self.lost_stracks at frame start (incl. last frame's removals)
        confirmed = np.flatnonzero(self.activated | (self.state == LOST))
        unconfirmed = np.flatnonzero(~self.activated & (self.state == TRACKED))
        pool = confirmed  # tracked (activated) + lost
        self._predict(pool)

        # 1) high-score detections vs tracked + lost
        ious = iou_matrix(_xyxy(self.mean[pool]), xyxy[hi])
        cost = 1 - (ious * score[hi][None, :] if self.fuse else ious)
        m, u_tr, u_det = _assign(cost, self.match_thresh)
        self._set(pool[m[:, 0]], hi[m[:, 1]], xyxy, score, cls)
        hi_left = hi[u_det]

        # 2) low-score detections vs remaining tracked (not lost)
        rem = pool[u_tr]
        rem = rem[self.state[rem] == TRACKED]
        m2, u2, _ = _assign(1 - iou_matrix(_xyxy(self.mean[rem]), xyxy[lo]), 0.5)
        self._set(rem[m2[:, 0]], lo[m2[:, 1]], xyxy, score, cls)
        newly_lost = rem[u2]
        self.state[newly_lost] = LOST

        # 3) unconfirmed tracks vs remaining high detections
        ious = iou_matrix(_xyxy(self.mean[unconfirmed]), xyxy[hi_left])
        cost = 1 - (ious * score[hi_left][None, :] if self.fuse else ious)
        m3, u3, u_det3 = _assign(cost, 0.7)
        self._set(unconfirmed[m3[:, 0]], hi_left[m3[:, 1]], xyxy, score, cls)
        removed = np.zeros(len(self.ids), bool)
        removed[unconfirmed[u3]] = True

        # 4) new tracks
        start = hi_left[u_det3]
        start = start[score[start] >= self.new]
        # Lost-track expiry exactly as Ultralytics 8.3: an expired track is marked removed but stays in the lost
        # list for one more frame (it can still be re-matched next frame and takes part in duplicate removal);
        # lost tracks whose id is in the (clipped) removed history are dropped.
        expired = was_lost & (self.state != TRACKED) & (self.frame - self.end > self.max_lost)
        drop_lost = (self.state >= LOST) & np.isin(self.ids, self.removed_ids)
        new_removed = [*self.ids[removed].tolist(), *self.ids[expired].tolist()]
        self.state[expired] = REMOVED
        self._keep(~(removed | drop_lost))
        self._new(xyxy[start], score[start], cls[start], start, activated=self.frame == 1)

        # 5) remove lost tracks that duplicate tracked ones (keep the older track)
        t, lidx = np.flatnonzero(self.state == TRACKED), np.flatnonzero(self.state >= LOST)
        if len(t) and len(lidx):
            d = 1 - iou_matrix(_xyxy(self.mean[t]), _xyxy(self.mean[lidx]))
            drop = np.zeros(len(self.ids), bool)
            for i, j in zip(*np.nonzero(d < 0.15)):
                a, b = t[i], lidx[j]
                # age as in Ultralytics: last updated frame - start frame (lost tracks stop ageing)
                age_a, age_b = self.end[a] - self.start[a], self.end[b] - self.start[b]
                drop[b if age_a > age_b else a] = True
            self._keep(~drop)

        self.removed_ids += new_removed
        if len(self.removed_ids) > 1000:
            self.removed_ids = self.removed_ids[-999:]

        out = np.flatnonzero((self.state == TRACKED) & self.activated)
        if len(out) == 0:
            return np.zeros((0, 8), np.float32)
        rows = np.concatenate(
            [
                _xyxy(self.mean[out]),
                self.ids[out, None],
                self.score[out, None],
                self.cls[out, None],
                self.det_idx[out, None],
            ],
            axis=1,
        )
        return rows[np.isfinite(rows).all(axis=1)].astype(np.float32)
