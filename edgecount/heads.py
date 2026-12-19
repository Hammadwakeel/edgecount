"""Head-centric helpers: head<->body association, virtual foot point, appearance embedding.

Heads are rarely fully hidden in a crowd, unlike feet and bodies. EdgeCount can track heads and use
the body box only when one is associated with the head. Counting lines are usually drawn on the
floor (and ground truth such as MOT17 is foot based), so each head track gets a *virtual foot*
point: the bottom of its associated full-body box if present, otherwise the head centre shifted
down by ``body_heads`` head heights (an adult is about 7-8 heads tall).
"""

from __future__ import annotations

import numpy as np


def associate_heads(heads: np.ndarray, bodies: np.ndarray, top_frac: float = 0.4) -> np.ndarray:
    """Match head boxes to body boxes (both (N, 4) xyxy). Returns body index per head or -1.

    A head may match a body if the head centre lies inside the body box's top ``top_frac`` and the
    head is narrower than the body. Score = fraction of the head box inside the body, minus the
    horizontal offset of the head centre from the body centre; assignment is one-to-one (Hungarian).
    """
    nh, nb = len(heads), len(bodies)
    out = np.full(nh, -1, dtype=np.int64)
    if nh == 0 or nb == 0:
        return out
    hx = (heads[:, 0] + heads[:, 2]) / 2
    hy = (heads[:, 1] + heads[:, 3]) / 2
    hw = heads[:, 2] - heads[:, 0]
    bw = bodies[:, 2] - bodies[:, 0]
    bh = bodies[:, 3] - bodies[:, 1]
    ix1 = np.maximum(heads[:, None, 0], bodies[None, :, 0])
    iy1 = np.maximum(heads[:, None, 1], bodies[None, :, 1])
    ix2 = np.minimum(heads[:, None, 2], bodies[None, :, 2])
    iy2 = np.minimum(heads[:, None, 3], bodies[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_h = np.maximum(hw * (heads[:, 3] - heads[:, 1]), 1e-6)
    contain = inter / area_h[:, None]
    in_x = (hx[:, None] >= bodies[None, :, 0]) & (hx[:, None] <= bodies[None, :, 2])
    in_top = (hy[:, None] >= bodies[None, :, 1]) & (hy[:, None] <= bodies[None, :, 1] + top_frac * bh[None, :])
    narrower = hw[:, None] < bw[None, :]
    valid = in_x & in_top & narrower & (contain > 0.5)
    offset = np.abs(hx[:, None] - (bodies[None, :, 0] + bodies[None, :, 2]) / 2) / np.maximum(bw[None, :], 1e-6)
    score = np.where(valid, contain - offset, -np.inf)
    if not np.isfinite(score).any():
        return out
    from .stitcher import _hungarian

    cost = np.where(np.isfinite(score), -score, 1e6)
    for i, j in _hungarian(cost):
        if np.isfinite(score[i, j]):
            out[i] = j
    return out


def virtual_foot(head: np.ndarray, body: np.ndarray | None, body_heads: float = 6.5) -> tuple[float, float]:
    """Foot point for a head box, using its body box if available and plausible."""
    hx = (head[0] + head[2]) / 2
    hh = head[3] - head[1]
    if body is not None and (body[3] - body[1]) >= 3.0 * hh:
        return float((body[0] + body[2]) / 2), float(body[3])
    return float(hx), float(head[3] + body_heads * hh)


def hsv_embedding(frame: np.ndarray, box, bins: int = 8) -> np.ndarray:
    """L2-normalised hue-saturation histogram of the box's central region (cheap appearance cue)."""
    import cv2

    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (int(round(float(v))) for v in box)
    # shrink to the central 60 % width, upper 60 % height (torso), avoiding background and legs
    cx1, cx2 = x1 + (x2 - x1) // 5, x2 - (x2 - x1) // 5
    cy1, cy2 = y1 + (y2 - y1) // 10, y1 + (y2 - y1) * 6 // 10
    cx1, cy1, cx2, cy2 = max(0, cx1), max(0, cy1), min(w, cx2), min(h, cy2)
    if cx2 - cx1 < 2 or cy2 - cy1 < 2:
        return np.zeros(bins * bins, np.float32)
    hsv = cv2.cvtColor(frame[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [bins, bins], [0, 180, 0, 256]).ravel().astype(np.float32)
    n = float(np.linalg.norm(hist))
    return hist / n if n > 0 else hist
