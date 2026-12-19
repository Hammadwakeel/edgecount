"""End-to-end pipeline run with a stub detector/tracker on a synthetic video (needs OpenCV, no GPU)."""

import json

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from edgecount import detector as det_mod  # noqa: E402
from edgecount.config import parse_config  # noqa: E402
from edgecount.pipeline import run  # noqa: E402

W, H, N = 320, 240, 60


def _box(i):
    # one "person" walking down the image from y=20 to y=220 over N frames
    y2 = 20 + i * (200 / (N - 1))
    return np.array([[140, y2 - 60, 180, y2]], np.float32)


class StubDetector:
    backend = "stub"

    def __init__(self, cfg):
        self.i = -1

    def warmup(self, frame, n=10):
        pass

    def __call__(self, frame):
        self.i += 1
        b = _box(self.i)
        return det_mod.Detections(
            b,
            np.array([0.9], np.float32),
            np.array([0.0], np.float32),
            None,
            {"preprocess": 1.0, "inference": 2.0, "postprocess": 0.5},
        )


class StubTracker:
    def __init__(self, cfg, frame_rate=30.0):
        pass

    def update(self, det, frame):
        return np.concatenate([det.xyxy, [[1, 0.9, 0, 0]]], axis=1).astype(np.float32)


@pytest.fixture()
def video(tmp_path):
    p = tmp_path / "walk.mp4"
    vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
    for i in range(N):
        f = np.full((H, W, 3), 40, np.uint8)
        x1, y1, x2, y2 = _box(i)[0].astype(int)
        cv2.rectangle(f, (x1, y1), (x2, y2), (200, 200, 200), -1)
        vw.write(f)
    vw.release()
    return p


def test_pipeline_counts_and_outputs(tmp_path, video, monkeypatch):
    monkeypatch.setattr(det_mod, "Detector", StubDetector)
    monkeypatch.setattr(det_mod, "Tracker", StubTracker)
    out = tmp_path / "run"
    cfg = parse_config(
        {
            "model": {"weights": "stub.pt"},
            "output": {"dir": str(out), "save_video": True, "video_codec": "mp4v", "state_every_s": 0.01},
            "sources": [
                {
                    "name": "cam",
                    "uri": str(video),
                    "coords": "normalized",
                    "lines": [{"name": "door", "p1": [0.1, 0.5], "p2": [0.9, 0.5]}],
                    "zones": [{"name": "top", "polygon": [[0, 0], [1, 0], [1, 0.4], [0, 0.4]]}],
                }
            ],
        }
    )
    s = run(cfg)
    assert not s["errors"], s["errors"]
    src = s["sources"][0]
    assert src["frames"] == N
    assert src["lines"]["door"] == {"in": 1, "out": 0}
    assert src["zones"]["top"]["visits"] == 1
    assert src["t_end_epoch"] >= src["t_start_epoch"] > 0
    ev = [json.loads(x) for x in (out / "events.jsonl").read_text().splitlines()]
    kinds = [e["event"] for e in ev]
    assert kinds.count("cross") == 1 and "zone_enter" in kinds and "zone_exit" in kinds
    assert (out / "cam_annotated.mp4").stat().st_size > 1000
    assert (out / "timings_cam.csv").read_text().splitlines()[0].startswith("frame,read_ms")
    state = json.loads((out / "state.json").read_text())
    assert state["sources"]["cam"]["lines"]["door"]["in"] == 1
    assert (out / "heatmap_cam.jpg").exists() and (out / "heatmap_cam.npy").exists()
