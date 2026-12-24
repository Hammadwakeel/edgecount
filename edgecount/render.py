"""Cheap overlays for the live multi-camera view (runs in the render thread, off the counting path)."""

from __future__ import annotations

import cv2
import numpy as np

YELLOW, GREEN, WHITE, BLACK, MAGENTA = (0, 220, 255), (60, 200, 60), (255, 255, 255), (0, 0, 0), (255, 60, 255)


def _colour(tid: int) -> tuple[int, int, int]:
    rng = (tid * 2654435761) & 0xFFFFFF
    return (64 + (rng & 0x7F), 64 + ((rng >> 8) & 0x7F), 64 + ((rng >> 16) & 0x7F))


def _label(img, text, org, scale, fg, bg, thick=1) -> None:
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = int(org[0]), int(max(org[1], h + 2))
    cv2.rectangle(img, (x, y - h - base - 2), (x + w + 4, y + 2), bg, -1)
    cv2.putText(img, text, (x + 2, y - base // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, thick, cv2.LINE_AA)


def overlay(frame: np.ndarray, res, cam, mode: str, reid=None) -> np.ndarray:
    img = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR) if frame.shape[2] == 4 else frame.copy()
    s = max(0.5, img.shape[0] / 720.0)
    th = max(1, int(round(2 * s)))
    if cam.roi is not None:
        cv2.polylines(img, [cam.roi.astype(np.int32)], True, (200, 200, 0), 1, cv2.LINE_AA)
    for row in res.tracks:
        x1, y1, x2, y2, tid = (int(v) for v in row[:5])
        c = _colour(tid)
        cv2.rectangle(img, (x1, y1), (x2, y2), c, th)
        tag = reid.label(cam.cfg.name, tid) if reid is not None else None
        if tag and tag.startswith("returning"):  # only returning visitors are highlighted (less clutter)
            cv2.rectangle(img, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), MAGENTA, th + 1)
            _label(img, tag, (x1, y1 - 2), 0.5 * s, WHITE, MAGENTA)
    for lc in cam.engine.counters:
        p1 = tuple(int(v) for v in lc.line.p1)
        p2 = tuple(int(v) for v in lc.line.p2)
        cv2.line(img, p1, p2, YELLOW, th + 1, cv2.LINE_AA)
        mx, my = (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        n = (dx * dx + dy * dy) ** 0.5 or 1.0
        nx, ny = (-dy / n, dx / n) if not lc.line.invert else (dy / n, -dx / n)
        L = 40 * s
        cv2.arrowedLine(img, (int(mx), int(my)), (int(mx + nx * L), int(my + ny * L)), GREEN, th, cv2.LINE_AA)
        _label(img, "IN", (int(mx + nx * L) + 4, int(my + ny * L) + 4), 0.5 * s, BLACK, GREEN)
    y = int(28 * s)
    _label(img, f"{cam.cfg.name}  [{mode}]  {cam.fps():.1f} FPS", (8, y), 0.65 * s, WHITE, (40, 40, 40), th)
    for lc in cam.engine.counters:
        y += int(30 * s)
        _label(img, f"{lc.line.name}: IN {lc.count_in}  OUT {lc.count_out}", (8, y), 0.65 * s, WHITE, (30, 90, 30), th)
    return img


def mosaic(tiles: list[np.ndarray], width: int, height: int) -> np.ndarray:
    """Tiles in a 1x1, 1x2 or 2x2 grid scaled into one width x height BGR frame."""
    n = len(tiles)
    cols = 1 if n == 1 else 2
    rows = 1 if n <= 2 else 2
    tw, th = width // cols, height // rows
    out = np.zeros((height, width, 3), np.uint8)
    if n == 2:  # side by side, vertically centred
        th = tw * height // width
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        y0 = r * th + ((height - th) // 2 if n == 2 else 0)
        out[y0 : y0 + th, c * tw : c * tw + tw] = cv2.resize(t, (tw, th), interpolation=cv2.INTER_AREA)
    return out


def panel(cams, reid, recent, width: int, height: int, infer_ms: float | None = None) -> np.ndarray:
    """Summary tile for the empty mosaic slot: totals per camera, re-identification, latest events."""
    img = np.full((height, width, 3), 24, np.uint8)
    s = height / 720.0
    y = int(50 * s)

    def put(text, colour=WHITE, scale=0.9, dy=44):
        nonlocal y
        cv2.putText(img, text, (int(30 * s), y), cv2.FONT_HERSHEY_SIMPLEX, scale * s, colour, max(1, int(2 * s)),
                    cv2.LINE_AA)  # fmt: skip
        y += int(dy * s)

    put("EdgeCount v3 - Jetson Orin Nano", YELLOW, 1.1, 56)
    tot_in = tot_out = 0
    for cam in cams:
        c_in = sum(lc.count_in for lc in cam.engine.counters)
        c_out = sum(lc.count_out for lc in cam.engine.counters)
        tot_in, tot_out = tot_in + c_in, tot_out + c_out
        put(f"{cam.cfg.name:<10} [{cam.mode or 'auto?'}]  in {c_in:>3}  out {c_out:>3}  {cam.fps():4.1f} FPS")
    put(f"total        in {tot_in:>3}  out {tot_out:>3}", GREEN, 1.0, 56)
    if infer_ms is not None:
        put(f"batched TensorRT inference p50 {infer_ms:.0f} ms", (200, 200, 200), 0.75)
    if reid is not None:
        st = reid.stats()
        n_v, n_r, n_x = st["gallery_size"], st["returning_events"], st["cross_camera_events"]
        put(f"visitors {n_v}  returning {n_r}  cross-camera {n_x}", MAGENTA, 0.8)
        put("privacy: embeddings only, no images stored", (200, 200, 200), 0.65)
        for e in [e for e in list(recent) if e.get("type") == "returning"][-4:][::-1]:
            put(f"returning #{e['visitor']} on {e['camera']} (seen {e['last_camera']}, {e['gap_s']:.0f}s ago)",
                MAGENTA, 0.65, 34)  # fmt: skip
    return img
