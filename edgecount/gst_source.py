"""Hardware video decode (NVDEC) through a ``gst-launch-1.0`` subprocess, with auto-reconnect for RTSP.

The container's OpenCV has no GStreamer support, so frames come over a pipe: GStreamer decodes H.264 on
NVDEC (``nvv4l2decoder``), scales on the VIC (``nvvidconv``) and writes raw BGRx frames to stdout. The CPU only
copies bytes. Encoding (overlay video) goes the other way through :class:`GstWriter` (x264, the Orin Nano has
no NVENC).
"""

from __future__ import annotations

import re
import shutil
import subprocess
import threading
import time
from collections import deque

import numpy as np

_CRED = re.compile(r"(rtsps?://)[^/\s]*@")  # greedy: passwords may contain "@"


def redact(text: str) -> str:
    """Hide ``user:password@`` in RTSP URLs (error messages are served by the health API)."""
    return _CRED.sub(lambda m: m.group(1) + "***@", text)


def _decode_chain(hw: bool, codec: str = "h264", drop_interval: int = 1) -> str:
    # config-interval=-1: repeat SPS/PPS before every IDR. RTSP cameras often send them only in the SDP, and
    # nvv4l2decoder then drops every frame ("Stream format not found").
    parse = ("h265parse" if codec == "h265" else "h264parse") + " config-interval=-1"
    if hw:  # drop-frame-interval N: the decoder outputs every N-th frame (no VIC work or pipe copy for the rest)
        drop = f" drop-frame-interval={drop_interval}" if drop_interval > 1 else ""
        return f"{parse} ! nvv4l2decoder{drop} ! nvvidconv"
    return f"{parse} ! {'avdec_h265' if codec == 'h265' else 'avdec_h264'} ! videoconvert ! videoscale"


def pipeline_for(
    uri: str,
    width: int,
    height: int,
    hw: bool = True,
    latency_ms: int = 200,
    codec: str = "h264",
    drop_interval: int = 1,
    realtime: bool = False,
) -> str:
    """gst-launch description that writes BGRx ``width``x``height`` frames to stdout.

    Only the video stream is used: cameras that also send audio (AAC/PCMU over RTP, or an audio track in the
    file) are handled by selecting the video pad explicitly."""
    if codec not in ("h264", "h265"):
        raise ValueError("codec must be 'h264' or 'h265'")
    if uri.startswith(("rtsp://", "rtsps://")):
        depay = "rtph265depay" if codec == "h265" else "rtph264depay"
        src = f'rtspsrc location="{uri}" latency={latency_ms} protocols=tcp ! application/x-rtp,media=video ! {depay}'
    else:
        src = f'filesrc location="{uri}" ! qtdemux name=d d.video_0 ! queue'
    caps = f"video/x-raw,format=BGRx,width={width},height={height}"
    sync = "true" if realtime else "false"  # files: realtime=True paces frames to their timestamps, like a camera
    return f"{src} ! {_decode_chain(hw, codec, drop_interval)} ! {caps} ! fdsink fd=1 sync={sync}"


class GstSource:
    """Frames from a file or RTSP URL. Live sources keep only the newest frame; files deliver every frame.

    For RTSP, a dead pipeline (EOF, error, or no frame for ``stall_s``) is restarted with exponential backoff
    (``reconnect_s`` .. ``max_backoff_s``, default 10 s). ``stats()`` reports
    frames, reconnects, and seconds since the last frame.
    """

    def __init__(
        self,
        uri: str,
        width: int,
        height: int,
        hw: bool = True,
        live: bool | None = None,
        stall_s: float = 5.0,
        reconnect_s: float = 1.0,
        queue: int = 4,
        live_buffer: int = 3,
        loop: bool = False,
        codec: str = "h264",
        drop_interval: int = 1,
        realtime: bool = False,
        max_backoff_s: float = 10.0,
    ):
        if shutil.which("gst-launch-1.0") is None:
            raise RuntimeError("gst-launch-1.0 not found")
        self.uri, self.w, self.h, self.hw, self.codec = uri, width, height, hw, codec
        self.drop_interval = max(1, int(drop_interval))
        self.realtime = realtime
        self.live = uri.startswith(("rtsp://", "rtsps://")) if live is None else live
        self.stall_s, self.reconnect_s, self.max_backoff_s = stall_s, reconnect_s, max_backoff_s
        self._spawn_t = 0.0
        self.loop = loop and not uri.startswith(("rtsp://", "rtsps://"))  # files: restart at end of file
        self.loops = 0
        self.size = width * height * 4
        # live: a short ring (oldest dropped) absorbs bursty network delivery without adding much latency
        self.frames: deque = deque(maxlen=live_buffer if self.live else queue)
        self.cv = threading.Condition()
        self.stop_ev = threading.Event()
        self.eof = False
        self.n_frames = 0
        self.reconnects = 0
        self.last_frame_t = 0.0
        self.connected = False
        self.last_error = ""
        self.proc: subprocess.Popen | None = None
        self.thread = threading.Thread(target=self._run, daemon=True, name=f"gst:{uri[-24:]}")
        self.thread.start()

    # ------------------------------------------------------------------
    def _spawn(self) -> subprocess.Popen:
        cmd = [
            "gst-launch-1.0",
            "-q",
            *pipeline_for(
                self.uri,
                self.w,
                self.h,
                self.hw,
                codec=self.codec,
                drop_interval=self.drop_interval,
                realtime=self.realtime,
            ).split(),
        ]
        # split() is safe here: locations are quoted only when they contain no spaces (see pipeline_for)
        return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)

    def _read_exact(self, f, n: int) -> bytes | None:
        buf = bytearray(n)
        view, got = memoryview(buf), 0
        while got < n:
            k = f.readinto(view[got:])
            if not k:
                return None
            got += k
        return buf  # bytearray: np.frombuffer gives a writable view without a copy

    def _stalled(self, now: float) -> bool:
        # Measured from the later of the last frame and this pipeline's start: after an outage the old
        # last_frame_t is stale, and using it killed every new pipeline before RTSP could connect (soak bug).
        return now - max(self.last_frame_t, self._spawn_t) > self.stall_s

    def _watchdog(self, proc: subprocess.Popen) -> None:
        while proc.poll() is None and not self.stop_ev.is_set():
            time.sleep(0.5)
            if self.live and self._stalled(time.monotonic()):
                self.last_error = f"stalled > {self.stall_s:.0f} s"
                proc.kill()
                return

    def _run(self) -> None:
        backoff = self.reconnect_s
        first = True
        while not self.stop_ev.is_set():
            if not first:
                if self.loop:
                    self.loops += 1
                else:
                    self.reconnects += 1
            first = False
            self._spawn_t = time.monotonic()
            try:
                proc = self.proc = self._spawn()
            except OSError as e:
                self.last_error = redact(str(e))
                proc = None
            if proc is not None:
                threading.Thread(target=self._watchdog, args=(proc,), daemon=True).start()
                got_any = False
                while not self.stop_ev.is_set():
                    buf = self._read_exact(proc.stdout, self.size)
                    if buf is None:
                        break
                    got_any = True
                    self.connected = True
                    frame = np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 4)
                    with self.cv:
                        if not self.live:
                            while len(self.frames) >= self.frames.maxlen and not self.stop_ev.is_set():
                                self.cv.wait(0.5)
                        self.frames.append(frame)
                        self.n_frames += 1
                        self.last_frame_t = time.monotonic()
                        self.cv.notify_all()
                self.connected = False
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
                err = proc.stderr.read().decode(errors="replace").strip() if proc.stderr else ""
                if err:
                    lines = err.splitlines()
                    bad = [ln for ln in lines if "ERROR" in ln or "EOS" in ln]
                    if bad or not self.last_error.startswith("stalled"):
                        self.last_error = redact(f"exit {proc.returncode}: " + (bad or lines)[-1][:300])
                if got_any:
                    backoff = self.reconnect_s
            if self.stop_ev.is_set() or not (self.live or self.loop):
                break
            if self.loop:
                continue
            self.stop_ev.wait(backoff)
            backoff = min(backoff * 2, self.max_backoff_s)
        with self.cv:
            self.eof = True
            self.cv.notify_all()

    # ------------------------------------------------------------------
    def read(self, timeout: float = 1.0) -> np.ndarray | None:
        """Next frame (files: every frame; live: oldest of a short ring); None on timeout or end of file."""
        with self.cv:
            end = time.monotonic() + timeout
            while not self.frames and not self.eof:
                left = end - time.monotonic()
                if left <= 0:
                    return None
                self.cv.wait(left)
            if not self.frames:
                return None
            fr = self.frames.popleft()
            self.cv.notify_all()
            return fr

    @property
    def finished(self) -> bool:
        return self.eof and not self.frames

    def stats(self) -> dict:
        age = time.monotonic() - self.last_frame_t if self.last_frame_t else None
        return {
            "connected": self.connected,
            "frames": self.n_frames,
            "reconnects": self.reconnects,
            "last_frame_age_s": None if age is None else round(age, 2),
            "last_error": self.last_error,
        }

    def close(self) -> None:
        self.stop_ev.set()
        with self.cv:
            self.cv.notify_all()
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
        self.thread.join(timeout=5)


class GstWriter:
    """Encode BGRx/BGR frames to H.264 MP4 in a gst-launch subprocess (x264, off the Python process)."""

    def __init__(self, path: str, width: int, height: int, fps: float, channels: int = 4, bitrate_kbps: int = 2500):
        fmt = "BGRx" if channels == 4 else "BGR"
        desc = (
            f"fdsrc fd=0 ! rawvideoparse format={fmt.lower()} width={width} height={height} "
            f"framerate={int(round(fps))}/1 ! videoconvert ! video/x-raw,format=I420 ! "
            f"x264enc speed-preset=ultrafast tune=zerolatency bitrate={bitrate_kbps} key-int-max={int(fps * 2)} ! "
            f"h264parse ! mp4mux ! filesink location={path}"
        )
        self.proc = subprocess.Popen(["gst-launch-1.0", "-e", "-q", *desc.split()], stdin=subprocess.PIPE)
        self.shape = (height, width, channels)

    def write(self, frame: np.ndarray) -> None:
        if frame.shape != self.shape:
            raise ValueError(f"frame {frame.shape} != writer {self.shape}")
        self.proc.stdin.write(np.ascontiguousarray(frame).data)

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        self.proc.wait(timeout=60)
