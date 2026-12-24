"""v3: vectorised tracker, multi-camera config/auto mode, overlays, ReID gallery logic, credential redaction."""

from types import SimpleNamespace

import numpy as np
import pytest

from edgecount.gst_source import GstSource, pipeline_for, redact
from edgecount.profiles import PROFILES, engine_cfg, line_cfg
from edgecount.render import mosaic

lap = pytest.importorskip("lap")


def test_redact_hides_credentials():
    s = "could not open rtsp://admin:p@ss:w0rd@cam.local:554/s1 (timeout)"
    assert "w0rd" not in redact(s) and "rtsp://***@cam.local:554/s1" in redact(s)
    assert redact("rtsp://cam.local/s1") == "rtsp://cam.local/s1"


def test_pipeline_uses_nvdec_and_tcp_for_rtsp():
    p = pipeline_for("rtsp://h/s", 1280, 720)
    assert "nvv4l2decoder" in p and "protocols=tcp" in p and "width=1280" in p
    assert "avdec_h264" in pipeline_for("a.mp4", 640, 360, hw=False)


def test_stall_watchdog_gives_a_new_pipeline_time_to_connect():
    # soak bug: after an outage the stale last_frame_t made every respawned pipeline look stalled at once
    src = object.__new__(GstSource)
    src.stall_s, src.last_frame_t = 5.0, 100.0
    src._spawn_t = 300.0  # respawned long after the last frame
    assert not src._stalled(302.0)  # 2 s after the spawn: still connecting
    assert src._stalled(306.0)  # 6 s without a frame since the spawn
    src.last_frame_t = 305.0
    assert not src._stalled(309.0)  # frames flow again


def test_mosaic_shapes():
    t = np.full((720, 1280, 3), 100, np.uint8)
    for n in (1, 2, 3, 4):
        assert mosaic([t] * n, 1280, 720).shape == (720, 1280, 3)


def test_profiles_scale_with_fps_and_resolution():
    e = engine_cfg(PROFILES["body"], 25 / 30)
    assert e.stitch.delay_frames == 50 and e.tracker.type == "fastbyte"
    from edgecount.config import LineConfig

    ln = line_cfg(PROFILES["body"], LineConfig("l", (0, 0), (1, 1)), 1.0, 720)
    assert ln.rearm_px == pytest.approx(200 * 720 / 1080) and ln.hysteresis_px == 5.0


# ---------------------------------------------------------------- FastByteTracker
def _boxes(t, n=3):
    return np.array([[100 + 200 * i + 5 * t, 100, 160 + 200 * i + 5 * t, 260] for i in range(n)], float)


def test_fastbyte_keeps_ids_on_moving_boxes():
    from edgecount.fasttrack import FastByteTracker

    trk = FastByteTracker(frame_rate=30)
    ids = None
    for t in range(20):
        out = trk.update(_boxes(t), np.full(3, 0.9), np.zeros(3))
        if t >= 1:
            cur = sorted(int(r[4]) for r in out)
            ids = ids or cur
            assert cur == ids
    assert len(ids) == 3


def test_fastbyte_lost_track_recovers_and_expires_one_frame_late():
    from edgecount.fasttrack import REMOVED, FastByteTracker

    trk = FastByteTracker(frame_rate=30, track_buffer=5)
    for t in range(5):
        trk.update(_boxes(t, 1), np.array([0.9]), np.zeros(1))
    tid = int(trk.ids[0])
    for _ in range(3):  # gap shorter than the buffer
        trk.update(np.zeros((0, 4)), np.zeros(0), np.zeros(0))
    out = trk.update(_boxes(5, 1), np.array([0.9]), np.zeros(1))
    assert [int(r[4]) for r in out] == [tid]
    for _ in range(6):  # 6 empty frames: frame - end = 6 > max_lost 5 -> marked removed, kept one more frame
        trk.update(np.zeros((0, 4)), np.zeros(0), np.zeros(0))
    assert trk.state[trk.ids == tid][0] == REMOVED
    trk.update(np.zeros((0, 4)), np.zeros(0), np.zeros(0))
    assert tid not in trk.ids


# ---------------------------------------------------------------- multi-camera config + auto mode
def test_load_multicam_env_and_normalized(tmp_path, monkeypatch):
    from edgecount.config import ConfigError
    from edgecount.multicam import load_multicam

    monkeypatch.setenv("CAM_HOST", "cam.local")
    p = tmp_path / "c.yaml"
    p.write_text(
        "engine: e.engine\ndecode: {width: 1000, height: 500}\ncameras:\n"
        "  - {name: a, uri: 'rtsp://${CAM_HOST}/1', coords: normalized, roi: [[0,0],[1,0],[1,1]],"
        " lines: [{name: d, p1: [0.1, 0.5], p2: [0.9, 0.5]}]}\n"
    )
    c = load_multicam(p)
    assert c.cameras[0].uri == "rtsp://cam.local/1"
    assert c.cameras[0].lines[0].p1 == (100.0, 250.0) and c.cameras[0].roi[2] == (1000.0, 500.0)
    p.write_text("engine: e\ncameras: [{name: a, uri: x, mode: crowd}]\n")
    with pytest.raises(ConfigError):
        load_multicam(p)


def _cam(mode="auto", fps=10.0):
    from edgecount.config import LineConfig
    from edgecount.multicam import Camera, CameraConfig

    cfg = CameraConfig("c", "x", mode, (LineConfig("door", (0, 360), (1280, 360)),), fps=fps, native_size=(1280, 720))
    return Camera(cfg, 1280, 720, threshold=55.19)


def _det(n_heads, t):
    heads = np.array([[20 * i, 300 + 3 * t, 20 * i + 12, 315 + 3 * t] for i in range(n_heads)], np.float32)
    return SimpleNamespace(xyxy=heads, conf=np.full(n_heads, 0.8, np.float32), cls=np.ones(n_heads, np.float32))


@pytest.mark.parametrize("n_heads, expect", [(60, "head"), (5, "body")])
def test_auto_mode_decides_after_window(n_heads, expect):
    cam = _cam()
    for t in range(cam.window):
        assert cam.mode is None
        cam.step(None, _det(n_heads, t), 0.0)
    # density = n_heads / 0.9216 MPx: 60 -> 65.1 >= 55.19 (head), 5 -> 5.4 (body)
    assert cam.mode == expect and list(cam.engines) == [expect]


# ---------------------------------------------------------------- ReID gallery
class _FakeEmb:
    def __init__(self, vecs):
        self.vecs = vecs

    def embed_images(self, crops):
        return np.stack([self.vecs.pop(0) for _ in crops])


def _reid(vecs):
    from edgecount.reid import ReIdService

    return ReIdService(None, threshold=0.7, min_gap_s=0.0, min_box_h=10, sample_at=(1,), track_timeout_s=0.0,
                       embedder=_FakeEmb(vecs), async_mode=False)  # fmt: skip


def _step(reid, cam_name, tid, frame):
    row = np.array([100, 100, 150, 250, tid, 0.9, 0, 0], np.float32)
    cam = SimpleNamespace(
        cfg=SimpleNamespace(name=cam_name), mode="body", last=(frame, SimpleNamespace(body_boxes=[(tid, row)]), "body")
    )
    return reid.on_step(cam, frame, [])  # fmt: skip


def test_reid_returning_and_cross_camera():
    a = np.eye(512, dtype=np.float32)[0]
    b = np.eye(512, dtype=np.float32)[1]
    reid = _reid([a, b, a * 0.9 + b * 0.1])
    frame = np.zeros((720, 1280, 3), np.uint8)
    assert _step(reid, "door", 1, frame) == []  # new visitor 1
    assert _step(reid, "door", 2, frame) == []  # different person -> visitor 2
    ev = _step(reid, "aisle", 7, frame)  # looks like visitor 1, other camera
    assert len(ev) == 1 and ev[0]["visitor"] == 1 and ev[0]["cross_camera"] and ev[0]["type"] == "returning"
    assert reid.label("aisle", 7) == "returning #1" and reid.stats()["stores_images"] is False
