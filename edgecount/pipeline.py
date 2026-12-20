"""Run loop: source -> detector -> tracker -> counters/zones/heatmap -> events, video, live state.

One thread per source; each has its own detector instance (TensorRT execution context) and
tracker. Per-frame timings are recorded so benchmarks use exactly the production path.

Latency definitions (milliseconds, per frame, measured with time.perf_counter):
  det_ms   = Ultralytics predict() call: letterbox/normalise + inference + NMS (incl. host<->GPU copies)
  track_ms = ByteTrack update
  count_ms = line counters + zones + heatmap + event logging
  e2e_ms   = det_ms + track_ms + count_ms   (the "processing latency" reported in results)
  loop_ms  = full iteration incl. frame decode/read, annotation and video encode
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .config import AppConfig, SourceConfig
from .engine import CountingEngine, EngineConfig
from .events import EventLogger, now_iso
from .fusion import RelinkConfig
from .heads import hsv_embedding
from .heatmap import HeatmapAccumulator, ZoneMonitor
from .stitcher import StitchConfig

log = logging.getLogger(__name__)
WARMUP_FRAMES = 10


def _prefetch(iterator, stop: threading.Event, size: int = 8):
    """Run ``iterator`` (frame decoding) in a background thread; OpenCV releases the GIL while decoding."""
    import queue

    q: queue.Queue = queue.Queue(maxsize=size)
    end = object()

    def worker():
        try:
            for item in iterator:
                while not stop.is_set():
                    try:
                        q.put(item, timeout=0.5)
                        break
                    except queue.Full:
                        continue
                if stop.is_set():
                    return
        except Exception as exc:  # surface decode errors in the consumer
            q.put(exc)
        finally:
            q.put(end)

    threading.Thread(target=worker, name="decode", daemon=True).start()
    while True:
        item = q.get()
        if item is end:
            return
        if isinstance(item, Exception):
            raise item
        yield item


def percentile(values, q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q)) if len(values) else 0.0


class LiveState:
    """Shared, thread-safe snapshot written to ``state.json`` for the dashboard/API."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self.data: dict = {"started": now_iso(), "sources": {}}

    def update(self, source: str, payload: dict) -> None:
        with self._lock:
            self.data["sources"][source] = payload
            self.data["updated"] = now_iso()

    def flush(self) -> None:
        with self._lock:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, indent=1))
            tmp.replace(self.path)


class SourceRunner(threading.Thread):
    def __init__(
        self,
        app: AppConfig,
        src: SourceConfig,
        out_dir: Path,
        events: EventLogger,
        state: LiveState,
        stop: threading.Event,
        max_frames: int | None = None,
        record_timings: bool = True,
        device_label: str = "",
    ):
        super().__init__(name=f"src-{src.name}", daemon=True)
        self.app, self.src, self.out_dir = app, src, out_dir
        self.events, self.state, self.stop_evt = events, state, stop
        self.max_frames = max_frames
        self.record_timings = record_timings
        self.device_label = device_label
        self.summary: dict = {}
        self.timings: list[tuple] = []
        self.error: str | None = None

    def run(self) -> None:
        try:
            self._run()
        except Exception as exc:  # surface errors to the main thread
            log.exception("source %s failed", self.src.name)
            self.error = f"{type(exc).__name__}: {exc}"

    def _run(self) -> None:
        from .annotate import VideoWriter, draw
        from .detector import Detector
        from .source import VideoSource

        app, out = self.app, self.out_dir
        vs = VideoSource(
            self.src.uri,
            loop=self.src.loop,
            realtime=self.src.realtime,
            fps=self.src.fps,
            use_gstreamer=self.src.use_gstreamer,
        )
        src = self.src.resolved(vs.width, vs.height)
        det = Detector(app.model)
        cc = app.counting
        stitch = StitchConfig(**cc.stitch) if cc.stitch is not None else None
        counting = CountingEngine(
            EngineConfig(
                mode=cc.mode,
                person_class=cc.person_class,
                head_class=cc.head_class,
                anchor=src.anchor if cc.mode == "body" else (cc.anchor or "foot"),
                body_heads=cc.body_heads,
                stitch=stitch,
                use_appearance=cc.use_appearance,
                relink=RelinkConfig(**cc.relink) if cc.relink is not None else None,
                bind_votes=cc.bind_votes,
                tracker=app.tracker,
            ),
            src.lines,
            vs.fps,
        )
        counters = counting.counters
        need_emb = (stitch is not None or cc.relink is not None) and cc.use_appearance
        zones = [ZoneMonitor(z, fps=vs.fps, max_age_frames=int(vs.fps)) for z in src.zones]
        heat = HeatmapAccumulator(vs.width, vs.height, cell=src.heatmap_cell)
        engine = f"{det.backend} {Path(app.model.weights).name} @{app.model.imgsz}"
        log.info(
            "source %s: %s %dx%d @ %.2f fps via %s, engine %s",
            src.name,
            src.uri,
            vs.width,
            vs.height,
            vs.fps,
            vs.backend,
            engine,
        )

        writer = None
        if app.output.save_video:
            writer = VideoWriter(out / f"{src.name}_annotated.mp4", vs.width, vs.height, vs.fps, app.output.video_codec)

        it = _prefetch(iter(vs), self.stop_evt)  # decode in a background thread
        first = None
        processed = 0
        e2e_hist: list[float] = []
        loop_hist: list[float] = []
        last_state = 0.0
        t_start = None
        last_frame = None
        frame_idx = -1
        epoch_start = 0.0
        while not self.stop_evt.is_set():
            t_loop = time.perf_counter()
            try:
                frame_idx, frame, video_s = next(it)
            except StopIteration:
                break
            t_read = time.perf_counter()
            if first is None:  # warm up on the first frame (CUDA/TensorRT lazy init), not timed
                first = frame
                det.warmup(frame, WARMUP_FRAMES)
                t_start = time.perf_counter()
                epoch_start = time.time()
                t_loop = t_read = t_start

            t0 = time.perf_counter()
            d = det(frame)
            t1 = time.perf_counter()
            emb = [hsv_embedding(frame, b) for b in d.xyxy] if need_emb else None
            step = counting.step(frame_idx, d.xyxy, d.conf, d.cls, frame, emb)
            tracks = step.tracks
            t2 = time.perf_counter()

            pts = step.anchors
            heat.add(p for _, p in pts)
            self._log_crossings(src.name, step.events, vs.fps)
            for zm in zones:
                for ev in zm.update(frame_idx, pts):
                    self.events.log(
                        source=src.name,
                        frame=frame_idx,
                        video_s=round(video_s, 3),
                        event=f"zone_{ev.event}",
                        name=ev.zone,
                        track_id=ev.track_id,
                        dwell_s=ev.dwell_s if ev.event == "exit" else "",
                    )
            t3 = time.perf_counter()

            det_ms, trk_ms, cnt_ms = (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3
            e2e = det_ms + trk_ms + cnt_ms
            e2e_hist.append(e2e)

            ann_ms = wr_ms = 0.0
            if writer is not None:
                recent = e2e_hist[-300:]
                fps_now = (len(loop_hist[-30:]) / (sum(loop_hist[-30:]) / 1e3)) if loop_hist else 0.0
                hud = {
                    "engine": engine,
                    "fps": fps_now,
                    "p50": percentile(recent, 50),
                    "p95": percentile(recent, 95),
                    "device": self.device_label,
                }
                img = draw(frame, tracks, counters, zones, heat if app.output.draw_heatmap else None, hud, src.anchor)
                t4 = time.perf_counter()
                writer.write(img)
                t5 = time.perf_counter()
                ann_ms, wr_ms = (t4 - t3) * 1e3, (t5 - t4) * 1e3
            loop_ms = (time.perf_counter() - t_loop) * 1e3
            loop_hist.append(loop_ms)
            processed += 1
            last_frame = frame
            if self.record_timings:
                sp = d.speed_ms or {}
                self.timings.append(
                    (
                        frame_idx,
                        round((t_read - t_loop) * 1e3, 3),
                        round(sp.get("preprocess", 0), 3),
                        round(sp.get("inference", 0), 3),
                        round(sp.get("postprocess", 0), 3),
                        round(det_ms, 3),
                        round(trk_ms, 3),
                        round(cnt_ms, 3),
                        round(e2e, 3),
                        round(ann_ms, 3),
                        round(wr_ms, 3),
                        round(loop_ms, 3),
                        len(d.xyxy),
                        len(tracks),
                    )
                )

            now = time.perf_counter()
            if app.output.state_every_s > 0 and now - last_state >= app.output.state_every_s:
                last_state = now
                self._publish(
                    src,
                    counters,
                    zones,
                    heat,
                    e2e_hist,
                    processed,
                    now - t_start,
                    len(tracks),
                    engine,
                    frame if app.output.draw_heatmap else None,
                )
            if self.max_frames and processed >= self.max_frames:
                break

        self._log_crossings(src.name, counting.finish(), vs.fps)  # flush the stitching delay buffer
        wall = (time.perf_counter() - t_start) if t_start else 0.0
        epoch_end = time.time()
        for zm in zones:
            for ev in zm.flush(frame_idx):
                self.events.log(
                    source=src.name,
                    frame=frame_idx,
                    event="zone_exit",
                    name=ev.zone,
                    track_id=ev.track_id,
                    dwell_s=ev.dwell_s,
                )
        if writer is not None:
            writer.close()
        vs.release()
        self.summary = {
            "source": src.name,
            "uri": src.uri,
            "backend": vs.backend,
            "width": vs.width,
            "height": vs.height,
            "source_fps": vs.fps,
            "engine": engine,
            "frames": processed,
            "wall_s": round(wall, 3),
            "t_start_epoch": round(epoch_start, 3) if t_start else None,
            "t_end_epoch": round(epoch_end, 3),
            "fps": round(processed / wall, 3) if wall > 0 else 0.0,
            "e2e_ms_p50": round(percentile(e2e_hist, 50), 3),
            "e2e_ms_p95": round(percentile(e2e_hist, 95), 3),
            "e2e_ms_mean": round(float(np.mean(e2e_hist)), 3) if e2e_hist else 0.0,
            "loop_ms_p50": round(percentile(loop_hist, 50), 3),
            "loop_ms_p95": round(percentile(loop_hist, 95), 3),
            "lines": {lc.line.name: {"in": lc.count_in, "out": lc.count_out} for lc in counters},
            "zones": {zm.zone.name: {"visits": zm.visits, "mean_dwell_s": round(zm.mean_dwell_s, 3)} for zm in zones},
            "hottest_cells": heat.hottest_cells(5),
        }
        self._publish(src, counters, zones, heat, e2e_hist, processed, wall, 0, engine, last_frame)
        np.save(out / f"heatmap_{src.name}.npy", heat.grid)

    def _log_crossings(self, source: str, events, fps: float) -> None:
        # with stitching, crossings are reported for frames that left the delay buffer
        for f, ev in events:
            self.events.log(
                source=source,
                frame=f,
                video_s=round(f / fps, 3) if fps else "",
                event="cross",
                name=ev.line,
                track_id=ev.track_id,
                direction=ev.direction,
                count_in=ev.count_in,
                count_out=ev.count_out,
            )

    def _publish(self, src, counters, zones, heat, e2e_hist, processed, wall, people, engine, frame) -> None:
        recent = e2e_hist[-300:]
        self.state.update(
            src.name,
            {
                "engine": engine,
                "frames": processed,
                "fps": round(processed / wall, 2) if wall > 0 else 0.0,
                "e2e_ms_p50": round(percentile(recent, 50), 2),
                "e2e_ms_p95": round(percentile(recent, 95), 2),
                "people": people,
                "lines": {lc.line.name: {"in": lc.count_in, "out": lc.count_out} for lc in counters},
                "zones": {
                    zm.zone.name: {
                        "occupancy": zm.occupancy,
                        "visits": zm.visits,
                        "mean_dwell_s": round(zm.mean_dwell_s, 2),
                    }
                    for zm in zones
                },
            },
        )
        self.state.flush()
        if frame is not None:
            try:
                import cv2

                cv2.imwrite(
                    str(self.out_dir / f"heatmap_{src.name}.jpg"),
                    heat.overlay(frame, alpha=0.55),
                    [cv2.IMWRITE_JPEG_QUALITY, 80],
                )
            except Exception:  # dashboard image is best effort
                log.debug("heatmap image write failed", exc_info=True)


TIMING_HEADER = (
    "frame,read_ms,pre_ms,infer_ms,post_ms,det_ms,track_ms,count_ms,e2e_ms,annotate_ms,write_ms,loop_ms,n_det,n_tracks"
)


def run(app: AppConfig, max_frames: int | None = None, record_timings: bool = True, device_label: str = "") -> dict:
    """Process all sources concurrently; write events, state, summary.json and timings CSVs."""
    out = Path(app.output.dir)
    out.mkdir(parents=True, exist_ok=True)
    events = EventLogger(out, app.output.events_csv, app.output.events_jsonl)
    state = LiveState(out / "state.json")
    stop = threading.Event()
    runners = [
        SourceRunner(app, s, out, events, state, stop, max_frames, record_timings, device_label) for s in app.sources
    ]
    t0 = time.perf_counter()
    for r in runners:
        r.start()
    try:
        while any(r.is_alive() for r in runners):
            for r in runners:
                r.join(timeout=0.5)
    except KeyboardInterrupt:
        log.warning("interrupted, stopping sources")
        stop.set()
        for r in runners:
            r.join(timeout=10)
    wall = time.perf_counter() - t0
    events.close()

    for r in runners:
        if record_timings and r.timings:
            with (out / f"timings_{r.src.name}.csv").open("w", encoding="utf-8") as fh:
                fh.write(TIMING_HEADER + "\n")
                fh.writelines(",".join(str(v) for v in row) + "\n" for row in r.timings)
    per = [r.summary for r in runners if r.summary]
    summary = {
        "finished": now_iso(),
        "wall_s_incl_startup": round(wall, 3),
        "n_sources": len(runners),
        "model": asdict(app.model),
        "tracker": asdict(app.tracker),
        "aggregate_fps": round(sum(s["frames"] for s in per) / max(s["wall_s"] for s in per), 3) if per else 0.0,
        "sources": per,
        "errors": {r.src.name: r.error for r in runners if r.error},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
