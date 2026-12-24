"""Live multi-camera counting on one Jetson: NVDEC decode, one batched TensorRT inference for all cameras,
vectorised tracking, per-camera counting profile (body / head / auto), health + metrics API, dashboard.

Threads: one gst-launch decoder process per camera (GstSource), one inference thread (batch of the newest
frame of every camera), the counting loop, and a render thread (overlays, snapshots, optional recording) that
never blocks counting: it drops frames when it is behind.
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from .config import ConfigError, LineConfig
from .engine import CountingEngine
from .profiles import AUTO_HEAD_CONF, AUTO_THRESHOLD_HEADS_PER_MPX, AUTO_WINDOW_S, PROFILES, engine_cfg, line_cfg

MODES = ("body", "head", "auto")


# ---------------------------------------------------------------- config
@dataclass
class CameraConfig:
    name: str
    uri: str
    mode: str = "auto"
    lines: tuple[LineConfig, ...] = ()
    roi: tuple[tuple[float, float], ...] = ()  # polygon in decode pixels; empty = whole frame
    fps: float = 25.0  # stream rate
    max_fps: float | None = 15.0  # live: decoder outputs every round(fps / max_fps)-th frame (NVDEC drops); None = all
    native_size: tuple[int, int] | None = None  # (w, h) of the camera image, for the auto-mode density
    codec: str = "h264"  # "h264" | "h265" (camera stream)
    loop: bool = False  # file sources: start again at the end (demos, benchmarks)
    realtime: bool = False  # file sources: play at the clip's frame rate and drop frames like a live camera
    coords: str = "pixels"  # "pixels" (decode resolution) | "normalized" (fractions of width / height)
    profile_overrides: dict = field(default_factory=dict)


@dataclass
class MultiCamConfig:
    engine: str
    cameras: list[CameraConfig]
    width: int = 1280
    height: int = 720
    hw_decode: bool = True
    conf: float = 0.05
    out_dir: str = "runs/multicam"
    record: str | None = None  # path of a mosaic MP4 of all cameras, or None
    record_fps: float = 15.0
    snapshot_hz: float = 2.0
    api_port: int = 8080
    reid: dict | None = None
    auto_threshold: float = AUTO_THRESHOLD_HEADS_PER_MPX
    stall_s: float = 5.0


def _pt(v, where: str) -> tuple[float, float]:
    if not isinstance(v, (list, tuple)) or len(v) != 2:
        raise ConfigError(f"{where}: expected [x, y]")
    return float(v[0]), float(v[1])


def load_multicam(path: str | Path) -> MultiCamConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    allowed = set(MultiCamConfig.__dataclass_fields__) | {"decode"}
    if set(raw) - allowed:
        raise ConfigError(f"unknown key(s) {sorted(set(raw) - allowed)}")
    if not raw.get("engine"):
        raise ConfigError("'engine' (TensorRT engine path) is required")
    dec = raw.pop("decode", {}) or {}
    W, H = int(dec.get("width", 1280)), int(dec.get("height", 720))
    cams = []
    for i, c in enumerate(raw.pop("cameras", None) or []):
        where = f"cameras[{i}]"
        extra = set(c) - set(CameraConfig.__dataclass_fields__)
        if extra:
            raise ConfigError(f"{where}: unknown key(s) {sorted(extra)}")
        mode = c.get("mode", "auto")
        if mode not in MODES:
            raise ConfigError(f"{where}: mode must be one of {MODES}")
        if c.get("coords", "pixels") not in ("pixels", "normalized"):
            raise ConfigError(f"{where}: coords must be 'pixels' or 'normalized'")
        sx, sy = (W, H) if c.get("coords") == "normalized" else (1.0, 1.0)

        def P(v, w, sx=sx, sy=sy):
            x, y = _pt(v, w)
            return (x * sx, y * sy)

        lines = []
        for j, ln in enumerate(c.get("lines") or []):
            lines.append(
                LineConfig(
                    str(ln.get("name", f"line{j}")),
                    P(ln["p1"], f"{where}.lines[{j}].p1"),
                    P(ln["p2"], f"{where}.lines[{j}].p2"),
                    invert=bool(ln.get("invert", False)),
                )
            )
        cams.append(
            CameraConfig(
                name=str(c.get("name", f"cam{i}")),
                uri=os.path.expandvars(str(c["uri"])),  # ${CAM_HOST} etc. from the environment
                mode=mode,
                lines=tuple(lines),
                roi=tuple(P(p, f"{where}.roi") for p in c.get("roi") or ()),
                fps=float(c.get("fps", 25.0)),
                max_fps=None if c.get("max_fps", 15.0) in (None, 0) else float(c.get("max_fps", 15.0)),
                native_size=tuple(c["native_size"]) if c.get("native_size") else None,
                coords=str(c.get("coords", "pixels")),
                loop=bool(c.get("loop", False)),
                realtime=bool(c.get("realtime", False)),
                codec=str(c.get("codec", "h264")),
                profile_overrides=dict(c.get("profile_overrides") or {}),
            )
        )
    if not cams:
        raise ConfigError("'cameras' must list at least one camera")
    if len({c.name for c in cams}) != len(cams):
        raise ConfigError("camera names must be unique")
    return MultiCamConfig(
        cameras=cams, width=W, height=H,
        hw_decode=bool(dec.get("hw", True)), **raw,
    )  # fmt: skip


# ---------------------------------------------------------------- per camera
class Camera:
    def __init__(self, cfg: CameraConfig, width: int, height: int, threshold: float, rate_limited: bool = True):
        self.cfg, self.w, self.h = cfg, width, height
        # processed frame rate: frame-count settings (stitching delay, cooldowns, auto window) scale with it
        n = max(1, round(cfg.fps / cfg.max_fps)) if (rate_limited and cfg.max_fps) else 1
        self.fps_eff = cfg.fps / n  # the decoder outputs every n-th frame
        self.k = self.fps_eff / 30.0
        self.threshold = threshold
        self.engines: dict[str, CountingEngine] = {}
        modes = ("body", "head") if cfg.mode == "auto" else (cfg.mode,)
        for m in modes:
            prof = {**PROFILES[m], **cfg.profile_overrides}
            lines = tuple(line_cfg(prof, ln, self.k, height) for ln in cfg.lines)
            self.engines[m] = CountingEngine(engine_cfg(prof, self.k), lines, self.fps_eff)
        self.mode = cfg.mode if cfg.mode != "auto" else None  # None = auto mode still deciding
        self.window = max(1, int(round(self.fps_eff * AUTO_WINDOW_S)))
        nw, nh = cfg.native_size or (width, height)
        self.native_mpx = nw * nh / 1e6
        self.head_counts: list[int] = []
        self.density: float | None = None
        self.roi = np.asarray(cfg.roi, np.float32) if len(cfg.roi) >= 3 else None
        self.frame_idx = 0
        self.t_done: deque = deque(maxlen=256)
        self.lat_ms: deque = deque(maxlen=512)
        self.last = None  # (frame, StepResult, mode) for the renderer
        self.events: list[dict] = []
        self.t_first = 0.0
        self.t_last = 0.0
        self.held: dict[str, list] = {}  # auto mode: events of each profile while deciding

    @property
    def engine(self) -> CountingEngine:
        return self.engines[self.mode or "body"]

    def _in_roi(self, xyxy: np.ndarray, cls: np.ndarray) -> np.ndarray:
        if self.roi is None or len(xyxy) == 0:
            return np.ones(len(xyxy), bool)
        import cv2

        px = (xyxy[:, 0] + xyxy[:, 2]) / 2
        py = np.where(cls == 1, (xyxy[:, 1] + xyxy[:, 3]) / 2, xyxy[:, 3])  # heads: centre, bodies: feet
        return np.array([cv2.pointPolygonTest(self.roi, (float(x), float(y)), False) >= 0 for x, y in zip(px, py)])

    def step(self, frame, det, t_frame: float) -> list[dict]:
        self.frame_idx += 1
        keep = self._in_roi(det.xyxy, det.cls)
        xyxy, conf, cls = det.xyxy[keep], det.conf[keep], det.cls[keep]
        new_events = []
        if self.mode is None:  # auto mode deciding: run both profiles, hold their events
            self.head_counts.append(int(((cls == 1) & (conf >= AUTO_HEAD_CONF)).sum()))
            results = {m: e.step(self.frame_idx, xyxy, conf, cls) for m, e in self.engines.items()}
            for m, r in results.items():
                self.held.setdefault(m, []).extend(r.events)
            res, evs = results["body"], []
            if len(self.head_counts) >= self.window:
                self.density = float(np.median(self.head_counts)) / self.native_mpx
                self.mode = "head" if self.density >= self.threshold else "body"
                self.engines = {self.mode: self.engines[self.mode]}  # both ran from frame 1: no count lost
                res, evs = results[self.mode], self.held.pop(self.mode, [])
                self.held.clear()
        else:
            res = self.engine.step(self.frame_idx, xyxy, conf, cls)
            evs = res.events
        for f, ev in evs:
            new_events.append(
                {
                    "t": time.time(), "camera": self.cfg.name, "line": ev.line, "direction": ev.direction,
                    "track_id": int(ev.track_id), "frame": int(f), "in": ev.count_in, "out": ev.count_out,
                }
            )  # fmt: skip
        now = time.monotonic()
        self.t_done.append(now)
        self.t_first = self.t_first or now
        self.t_last = now
        self.lat_ms.append((now - t_frame) * 1e3)
        self.last = (frame, res, self.mode or "auto?")
        return new_events

    def fps_avg(self) -> float:
        """Frames per second from the first to the last processed frame (whole run)."""
        return (self.frame_idx - 1) / (self.t_last - self.t_first) if self.t_last > self.t_first else 0.0

    def fps(self, horizon_s: float = 5.0) -> float:
        if len(self.t_done) < 2:
            return 0.0
        now = time.monotonic()
        ts = [t for t in self.t_done if now - t <= horizon_s]
        return (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) >= 2 and ts[-1] > ts[0] else 0.0

    def counts(self) -> dict:
        return {lc.line.name: {"in": lc.count_in, "out": lc.count_out} for lc in self.engine.counters}


# ---------------------------------------------------------------- service
class MultiCamService:
    def __init__(self, cfg: MultiCamConfig, max_seconds: float | None = None, file_mode: bool = False):
        import torch

        from .gpu_detector import GpuDetector
        from .gst_source import GstSource

        torch.set_num_threads(1)  # CPU-side torch ops are tiny here; extra intra-op threads only spin

        self.cfg = cfg
        self.max_seconds = max_seconds
        self.out = Path(cfg.out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.det = GpuDetector(cfg.engine, conf=cfg.conf, classes=(0, 1))
        if self.det.batch < len(cfg.cameras):
            raise ConfigError(f"engine batch {self.det.batch} < {len(cfg.cameras)} cameras")
        self.cams = [
            Camera(c, cfg.width, cfg.height, cfg.auto_threshold, rate_limited=not file_mode) for c in cfg.cameras
        ]
        self.srcs = [
            GstSource(
                c.uri,
                cfg.width,
                cfg.height,
                cfg.hw_decode,
                live=False if file_mode else (True if c.realtime else None),
                realtime=c.realtime and not file_mode,
                stall_s=cfg.stall_s,
                loop=c.loop,
                codec=c.codec,
                drop_interval=1 if file_mode or not c.max_fps else max(1, round(c.fps / c.max_fps)),
            )  # fmt: skip
            for c in cfg.cameras
        ]
        self.file_mode = file_mode
        self.stop = threading.Event()
        self.q: queue.Queue = queue.Queue(maxsize=2)
        self.render_q: queue.Queue = queue.Queue(maxsize=2)
        self.infer_ms: deque = deque(maxlen=512)
        self.batch_sizes: deque = deque(maxlen=512)
        self.t0 = time.monotonic()
        self.snapshots: dict[str, bytes] = {}
        self.events_fh = (self.out / "events.jsonl").open("a", encoding="utf-8")
        self.recent: deque = deque(maxlen=200)
        self.lock = threading.Lock()
        self.reid = None
        if cfg.reid:
            from .reid import ReIdService

            self.reid = ReIdService(**cfg.reid)

    # ---- inference thread
    def _infer_loop(self) -> None:
        warm = np.zeros((self.cfg.height, self.cfg.width, 4), np.uint8)
        self.det.warmup(warm, 3)
        while not self.stop.is_set():
            frames, idx, ts = [], [], []
            for i, s in enumerate(self.srcs):
                # live: take whatever is ready now, never wait on one camera while others have frames
                fr = s.read(timeout=0.0 if not self.file_mode else 0.5)
                if fr is not None:
                    frames.append(fr)
                    idx.append(i)
                    ts.append(time.monotonic())
            if not frames:
                if self.file_mode and all(s.finished for s in self.srcs):
                    break
                time.sleep(0.002)
                continue
            t = time.perf_counter()
            dets = self.det(frames)
            self.infer_ms.append((time.perf_counter() - t) * 1e3)
            self.batch_sizes.append(len(frames))
            self._put((idx, frames, dets, ts))
        self._put(None, force=True)

    def _put(self, item, force: bool = False) -> None:
        """Queue put that gives up when the service stops (a blocked put would hang the shutdown)."""
        while True:
            try:
                self.q.put(item, timeout=0.2)
                return
            except queue.Full:
                if self.stop.is_set():
                    if not force:
                        return
                    try:  # make room for the end marker
                        self.q.get_nowait()
                    except queue.Empty:
                        pass

    # ---- render thread
    def _render_loop(self) -> None:
        import cv2

        from .render import mosaic, overlay, panel

        writer = None
        if self.cfg.record:
            from .gst_source import GstWriter

            writer = GstWriter(self.cfg.record, self.cfg.width, self.cfg.height, self.cfg.record_fps, channels=3)
        next_snap = 0.0
        t_rec, written = 0.0, 0
        while True:
            item = self.render_q.get()
            if item is None:
                break
            tiles = []
            for cam in self.cams:
                if cam.last is None:
                    tiles.append(np.zeros((self.cfg.height, self.cfg.width, 3), np.uint8))
                    continue
                frame, res, mode = cam.last
                tiles.append(overlay(frame, res, cam, mode, self.reid))
            now = time.monotonic()
            if now >= next_snap:
                for cam, img in zip(self.cams, tiles):
                    ok, jpg = cv2.imencode(".jpg", cv2.resize(img, (640, 360)), [cv2.IMWRITE_JPEG_QUALITY, 70])
                    if ok:
                        self.snapshots[cam.cfg.name] = jpg.tobytes()
                next_snap = now + 1.0 / max(self.cfg.snapshot_hz, 0.1)
            if writer is not None:
                if len(tiles) == 3:
                    ims = float(np.median(list(self.infer_ms))) if self.infer_ms else None
                    tiles.append(panel(self.cams, self.reid, self.recent, self.cfg.width, self.cfg.height, ims))
                img = mosaic(tiles, self.cfg.width, self.cfg.height)
                t_rec = t_rec or time.monotonic()
                due = int((time.monotonic() - t_rec) * self.cfg.record_fps) + 1
                for _ in range(max(1, min(due - written, 5))):  # recording plays back in real time
                    writer.write(img)
                    written += 1
        if writer is not None:
            writer.close()

    # ---- main loop
    def run(self) -> dict:
        threads = [
            threading.Thread(target=self._infer_loop, daemon=True, name="infer"),
            threading.Thread(target=self._render_loop, daemon=True, name="render"),
        ]
        for t in threads:
            t.start()
        last_state = 0.0
        render_dt = 1.0 / (self.cfg.record_fps if self.cfg.record else max(self.cfg.snapshot_hz, 0.5))
        next_render = 0.0
        while not self.stop.is_set():
            try:
                item = self.q.get(timeout=0.5)
            except queue.Empty:  # no camera delivers frames: keep serving health/state, honour max_seconds
                item = ()
            if item is None:
                break
            if self.max_seconds and time.monotonic() - self.t0 > self.max_seconds:
                break
            if not item:
                if time.monotonic() - last_state > 1.0:
                    (self.out / "state.json").write_text(json.dumps(self.state()))
                    last_state = time.monotonic()
                continue
            idx, frames, dets, ts = item
            for i, fr, d, t in zip(idx, frames, dets, ts):
                cam = self.cams[i]
                evs = cam.step(fr, d, t)
                if self.reid is not None:
                    evs = self.reid.on_step(cam, fr, evs)
                for e in evs:
                    self.events_fh.write(json.dumps(e) + "\n")
                    self.recent.append(e)
            if time.monotonic() >= next_render:  # overlays at a wall-clock rate, independent of camera count
                next_render = time.monotonic() + render_dt
                try:
                    self.render_q.put_nowait(1)
                except queue.Full:
                    pass
            now = time.monotonic()
            if now - last_state > 1.0:
                self.events_fh.flush()
                (self.out / "state.json").write_text(json.dumps(self.state()))
                last_state = now
            if self.max_seconds and now - self.t0 > self.max_seconds:
                break
        self.stop.set()
        self.render_q.put(None)
        for t in threads:
            t.join(timeout=30)
        self.final_sources = [s.stats() for s in self.srcs]  # health as it was while running
        for s in self.srcs:
            s.close()
        for cam in self.cams:
            for f, ev in cam.engine.finish():  # crossings still held in the stitching delay buffer
                e = {"t": time.time(), "camera": cam.cfg.name, "line": ev.line, "direction": ev.direction,
                     "track_id": int(ev.track_id), "frame": int(f), "in": ev.count_in, "out": ev.count_out}  # fmt: skip
                self.events_fh.write(json.dumps(e) + "\n")
        self.events_fh.close()
        st = self.state()
        (self.out / "state.json").write_text(json.dumps(st))
        return st

    # ---- reporting
    def state(self) -> dict:
        def pct(v, q):
            return round(float(np.percentile(list(v), q)), 2) if len(v) else None

        cams = []
        final = getattr(self, "final_sources", None)
        for k, (cam, src) in enumerate(zip(self.cams, self.srcs)):
            s = final[k] if final else src.stats()
            healthy = s["connected"] and (s["last_frame_age_s"] or 0) < self.cfg.stall_s
            cams.append(
                {
                    "name": cam.cfg.name, "mode": cam.mode or "auto (deciding)", "configured_mode": cam.cfg.mode,
                    "density_heads_per_mpx": None if cam.density is None else round(cam.density, 2),
                    "fps": round(cam.fps(), 2), "frames": cam.frame_idx, "fps_avg": round(cam.fps_avg(), 2),
                    "latency_ms_p50": pct(cam.lat_ms, 50),
                    "latency_ms_p95": pct(cam.lat_ms, 95), "counts": cam.counts(),
                    "people_now": 0 if cam.last is None else len(cam.last[1].tracks), "healthy": bool(healthy),
                    "source": s,
                }
            )  # fmt: skip
        return {
            "uptime_s": round(time.monotonic() - self.t0, 1),
            "status": "ok" if all(c["healthy"] for c in cams) else "degraded",
            "cameras": cams,
            "infer_ms_p50": pct(self.infer_ms, 50),
            "infer_ms_p95": pct(self.infer_ms, 95),
            "batch_mean": round(float(np.mean(self.batch_sizes)), 2) if self.batch_sizes else None,
            "engine": Path(self.cfg.engine).name,
            "rss_mb": _rss_mb(),
            "reid": None if self.reid is None else self.reid.stats(),
        }


def _rss_mb() -> float | None:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024, 1)
    except OSError:
        return None
    return None
