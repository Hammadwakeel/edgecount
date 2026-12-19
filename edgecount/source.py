"""Video sources: video file, image folder (e.g. MOT17 img1/), RTSP URL or camera index.

RTSP: on a Jetson, OpenCV built with GStreamer can use the hardware decoder through
``nvv4l2decoder``; if that pipeline cannot be opened we fall back to OpenCV/FFmpeg.
Live sources reconnect with exponential back-off.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

log = logging.getLogger(__name__)

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def gst_rtsp_pipeline(uri: str, latency_ms: int = 200, codec: str = "h264") -> str:
    """GStreamer pipeline for Jetson hardware decoding of an RTSP stream into BGR frames."""
    depay = "rtph265depay ! h265parse" if codec == "h265" else "rtph264depay ! h264parse"
    return (
        f"rtspsrc location={uri} latency={latency_ms} protocols=tcp ! {depay} ! nvv4l2decoder ! "
        "nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! "
        "appsink drop=true max-buffers=2 sync=false"
    )


def gstreamer_available() -> bool:
    import cv2

    info = cv2.getBuildInformation()
    for line in info.splitlines():
        if "GStreamer" in line:
            return "YES" in line
    return False


class VideoSource:
    """Iterate frames as ``(frame_index, bgr_frame, timestamp_s)``."""

    def __init__(
        self,
        uri: str,
        loop: bool = False,
        realtime: bool = False,
        fps: float | None = None,
        use_gstreamer: bool = True,
        reconnect: bool = True,
    ):
        self.uri = uri
        self.loop = loop
        self.realtime = realtime
        self.use_gstreamer = use_gstreamer
        self.reconnect = reconnect
        self.kind = self._kind(uri)
        self._images: list[Path] = []
        self._cap = None
        self.backend = ""
        self._open()
        self.fps = float(fps) if fps else self._probe_fps()
        self.width, self.height = self._probe_size()

    @staticmethod
    def _kind(uri: str) -> str:
        if uri.isdigit():
            return "camera"
        if uri.lower().startswith(("rtsp://", "rtsps://", "rtmp://", "http://", "https://")):
            return "stream"
        if Path(uri).is_dir():
            return "images"
        return "file"

    @property
    def is_live(self) -> bool:
        return self.kind in ("camera", "stream")

    def _open(self) -> None:
        import cv2

        if self.kind == "images":
            self._images = sorted(p for p in Path(self.uri).iterdir() if p.suffix.lower() in IMG_EXT)
            if not self._images:
                raise FileNotFoundError(f"no images in {self.uri}")
            self.backend = "images"
            return
        if self.kind == "file" and not Path(self.uri).is_file():
            raise FileNotFoundError(self.uri)
        cap = None
        is_rtsp = self.kind == "stream" and self.uri.lower().startswith("rtsp")
        if is_rtsp and self.use_gstreamer and gstreamer_available():
            cap = cv2.VideoCapture(gst_rtsp_pipeline(self.uri), cv2.CAP_GSTREAMER)
            if cap.isOpened():
                self.backend = "gstreamer-nvv4l2decoder"
            else:
                log.warning("GStreamer RTSP pipeline failed, falling back to FFmpeg")
                cap = None
        if cap is None:
            if self.kind == "camera":
                cap = cv2.VideoCapture(int(self.uri))
            else:
                cap = cv2.VideoCapture(self.uri, cv2.CAP_FFMPEG)
            self.backend = "ffmpeg" if self.kind != "camera" else "v4l2"
        if not cap.isOpened():
            raise RuntimeError(f"cannot open video source {self.uri!r}")
        self._cap = cap

    def _probe_fps(self) -> float:
        if self.kind == "images":
            ini = Path(self.uri).parent / "seqinfo.ini"  # MOTChallenge layout
            if ini.is_file():
                for line in ini.read_text().splitlines():
                    if line.lower().startswith("framerate="):
                        return float(line.split("=", 1)[1])
            return 30.0
        import cv2

        fps = self._cap.get(cv2.CAP_PROP_FPS)
        return float(fps) if fps and 1.0 <= fps <= 240.0 else 30.0

    def _probe_size(self) -> tuple[int, int]:
        if self.kind == "images":
            import cv2

            im = cv2.imread(str(self._images[0]))
            return im.shape[1], im.shape[0]
        import cv2

        return int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    @property
    def frame_count(self) -> int | None:
        if self.kind == "images":
            return len(self._images)
        if self.kind == "file":
            import cv2

            n = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
            return n if n > 0 else None
        return None

    def __iter__(self):
        import cv2

        idx = 0  # index of the source frame (counts dropped frames too, for realtime pacing)
        t0 = time.perf_counter()
        backoff = 1.0
        while True:
            if self.kind == "images":
                if idx >= len(self._images):
                    if not self.loop:
                        return
                    idx = 0
                    t0 = time.perf_counter()
                frame = cv2.imread(str(self._images[idx]))
                ok = frame is not None
            else:
                ok, frame = self._cap.read()
                if not ok:
                    if self.kind == "file" and self.loop:
                        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        idx = 0
                        t0 = time.perf_counter()
                        continue
                    if self.is_live and self.reconnect:
                        log.warning("source %s lost, reconnecting in %.0fs", self.uri, backoff)
                        self._cap.release()
                        time.sleep(backoff)
                        backoff = min(backoff * 2, 30.0)
                        try:
                            self._open()
                        except RuntimeError:
                            pass
                        continue
                    return
                backoff = 1.0
            if self.realtime and not self.is_live:
                # pace like a camera: wait for the frame's due time, skip frames that are late
                due = idx / self.fps
                now = time.perf_counter() - t0
                if now < due:
                    time.sleep(due - now)
                elif now - due > 1.0 / self.fps:
                    idx += 1
                    continue
            yield idx, frame, idx / self.fps
            idx += 1

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
