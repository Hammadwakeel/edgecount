"""Frame annotation (boxes, IDs, lines, zones, counters, heatmap, HUD) and video writing."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .counter import LineCounter
from .heatmap import HeatmapAccumulator, ZoneMonitor

GREEN, RED, YELLOW = (80, 220, 80), (60, 60, 235), (0, 220, 255)
WHITE, BLACK, CYAN = (255, 255, 255), (0, 0, 0), (230, 200, 40)


def _colour(tid: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(int(tid) * 7919)
    c = rng.integers(60, 255, 3)
    return int(c[0]), int(c[1]), int(c[2])


def _label(img, text, org, scale=0.55, fg=WHITE, bg=BLACK, thick=1):
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = int(org[0]), int(org[1])
    cv2.rectangle(img, (x, y - h - base - 2), (x + w + 4, y + 2), bg, -1)
    cv2.putText(img, text, (x + 2, y - base + 1), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, thick, cv2.LINE_AA)


def draw(
    frame: np.ndarray,
    tracks: np.ndarray,
    counters: list[LineCounter],
    zones: list[ZoneMonitor],
    heatmap: HeatmapAccumulator | None,
    hud: dict,
    anchor: str = "bottom",
) -> np.ndarray:
    blur = (max(31, frame.shape[1] // 30)) | 1  # heatmap smoothing scales with resolution
    img = heatmap.overlay(frame, blur_px=blur, refresh_frames=10) if heatmap is not None else frame.copy()
    s = max(0.5, img.shape[0] / 1080.0)  # scale drawing with resolution
    th = max(1, int(round(2 * s)))

    for zm in zones:
        pts = np.asarray(zm.zone.polygon, np.int32)
        cv2.polylines(img, [pts], True, CYAN, th, cv2.LINE_AA)
        x, y = pts[:, 0].min(), pts[:, 1].min()
        _label(
            img,
            f"{zm.zone.name}: {zm.occupancy} now, avg {zm.mean_dwell_s:.1f}s",
            (x + 4, y + int(24 * s)),
            0.55 * s,
            CYAN,
        )

    for row in tracks:
        x1, y1, x2, y2, tid = (int(v) for v in row[:5])
        c = _colour(tid)
        cv2.rectangle(img, (x1, y1), (x2, y2), c, th)
        _label(img, f"#{tid}", (x1, y1), 0.5 * s, BLACK, c)
        ax, ay = (x1 + x2) // 2, (y2 if anchor == "bottom" else (y1 + y2) // 2)
        cv2.circle(img, (ax, ay), max(2, th + 1), c, -1)

    for lc in counters:
        p1 = tuple(int(v) for v in lc.line.p1)
        p2 = tuple(int(v) for v in lc.line.p2)
        cv2.line(img, p1, p2, YELLOW, th + 1, cv2.LINE_AA)
        # arrow showing the "in" direction (towards the right-hand side of p1->p2)
        mx, my = (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        n = (dx * dx + dy * dy) ** 0.5 or 1.0
        nx, ny = -dy / n, dx / n
        if lc.line.invert:
            nx, ny = -nx, -ny
        L = 60 * s
        cv2.arrowedLine(
            img, (int(mx), int(my)), (int(mx + nx * L), int(my + ny * L)), GREEN, th, cv2.LINE_AA, tipLength=0.35
        )
        _label(img, "IN", (int(mx + nx * L) + 4, int(my + ny * L) + 4), 0.5 * s, BLACK, GREEN)
        _label(img, lc.line.name, (p1[0] + 4, p1[1] - 6), 0.5 * s, BLACK, YELLOW)

    # counter panel (top-left)
    y = int(34 * s)
    for lc in counters:
        _label(
            img,
            f"{lc.line.name}  IN {lc.count_in}   OUT {lc.count_out}",
            (int(12 * s), y),
            1.1 * s,
            WHITE,
            (30, 30, 30),
            max(2, th),
        )
        y += int(46 * s)
    # HUD (top-right)
    lines = [
        f"{hud.get('engine', '')}",
        f"FPS {hud.get('fps', 0):.1f}",
        f"latency p50 {hud.get('p50', 0):.1f} ms  p95 {hud.get('p95', 0):.1f} ms",
        f"people {len(tracks)}",
    ]
    if hud.get("device"):
        lines.append(hud["device"])
    y = int(36 * s)
    for t in lines:
        (w, _), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.75 * s, max(1, th - 1))
        _label(img, t, (img.shape[1] - w - int(16 * s), y), 0.75 * s, (200, 255, 200), (20, 20, 20), max(1, th - 1))
        y += int(34 * s)
    return img


class VideoWriter:
    """H.264 via an ffmpeg pipe when ffmpeg+libx264 exist, else OpenCV mp4v."""

    def __init__(self, path: str | Path, width: int, height: int, fps: float, codec: str = "auto"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._proc = None
        self._cv = None
        ff = shutil.which("ffmpeg")
        if codec == "auto" and ff:
            self._proc = subprocess.Popen(
                [
                    ff,
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "bgr24",
                    "-s",
                    f"{width}x{height}",
                    "-r",
                    f"{fps:.3f}",
                    "-i",
                    "-",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "26",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(self.path),
                ],
                stdin=subprocess.PIPE,
            )
            self.codec = "h264(ffmpeg)"
        else:
            self._cv = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            self.codec = "mp4v(opencv)"

        import queue
        import threading

        self._q: queue.Queue = queue.Queue(maxsize=16)
        self._t = threading.Thread(target=self._drain, name="encode", daemon=True)
        self._t.start()

    def _drain(self) -> None:
        while True:
            frame = self._q.get()
            if frame is None:
                return
            if self._proc is not None:
                self._proc.stdin.write(frame.tobytes())
            else:
                self._cv.write(frame)

    def write(self, frame: np.ndarray) -> None:
        """Queue a frame; encoding happens in a background thread (blocks only if 16 frames behind)."""
        self._q.put(np.ascontiguousarray(frame))

    def close(self) -> None:
        self._q.put(None)
        self._t.join()
        if self._proc is not None:
            self._proc.stdin.close()
            self._proc.wait()
            self._proc = None
        if self._cv is not None:
            self._cv.release()
            self._cv = None
