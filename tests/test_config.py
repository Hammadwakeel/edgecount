import textwrap

import pytest

from edgecount.config import ConfigError, load_config, parse_config

GOOD = """
model:
  weights: models/yolo11n_fp16.engine
  conf: 0.3
  classes: [0]
  device: 0
sources:
  - name: entrance
    uri: rtsp://camera.local/stream1
    lines:
      - name: door
        p1: [100, 400]
        p2: [1100, 400]
        hysteresis_px: 4
  - name: aisle
    uri: media/aisle.mp4
    coords: normalized
    anchor: center
    zones:
      - name: shelf
        polygon: [[0.1, 0.1], [0.5, 0.1], [0.5, 0.6]]
output:
  dir: runs/test
  save_video: false
"""


def write(tmp_path, text):
    p = tmp_path / "cfg.yaml"
    p.write_text(textwrap.dedent(text))
    return p


def test_load_good_config(tmp_path):
    cfg = load_config(write(tmp_path, GOOD))
    assert [s.name for s in cfg.sources] == ["entrance", "aisle"]
    assert cfg.model.weights.endswith(".engine") and cfg.model.conf == 0.3 and cfg.model.device == "0"
    assert cfg.model.classes == (0,)
    ln = cfg.sources[0].lines[0]
    assert ln.p1 == (100.0, 400.0) and ln.hysteresis_px == 4 and not ln.invert
    assert cfg.output.save_video is False and cfg.output.dir == "runs/test"
    assert cfg.tracker.type == "bytetrack"  # default


def test_normalized_coordinates_resolve_to_pixels(tmp_path):
    cfg = load_config(write(tmp_path, GOOD))
    aisle = cfg.sources[1].resolved(1920, 1080)
    assert aisle.coords == "pixels"
    assert aisle.zones[0].polygon[1] == pytest.approx((960.0, 108.0))
    # pixel sources are returned unchanged
    assert cfg.sources[0].resolved(1920, 1080) is cfg.sources[0]


def test_overrides(tmp_path):
    cfg = load_config(write(tmp_path, GOOD), {"model": {"weights": "yolo11n.pt"}, "output": {"dir": "x"}})
    assert cfg.model.weights == "yolo11n.pt" and cfg.model.conf == 0.3 and cfg.output.dir == "x"


def test_example_configs_are_valid():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "configs"
    files = sorted(root.glob("*.yaml"))
    assert files, "no example configs"
    for f in files:
        load_config(f)


@pytest.mark.parametrize(
    "raw, msg",
    [
        ({}, "sources"),
        ({"sources": []}, "sources"),
        ({"sources": [{"name": "a"}]}, "uri"),
        ({"sources": [{"uri": "a"}, {"uri": "b", "name": "cam0"}]}, "duplicate source"),
        ({"sources": [{"uri": "a", "lines": [{"p1": [0, 0], "p2": [0, 0]}]}]}, "differ"),
        ({"sources": [{"uri": "a", "lines": [{"p1": [0, 0]}]}]}, "p2"),
        ({"sources": [{"uri": "a", "lines": [{"p1": [0, "x"], "p2": [1, 1]}]}]}, "numbers"),
        ({"sources": [{"uri": "a", "zones": [{"polygon": [[0, 0], [1, 1]]}]}]}, "3 points"),
        ({"sources": [{"uri": "a", "coords": "normalized", "lines": [{"p1": [0, 0], "p2": [2, 1]}]}]}, "within"),
        ({"sources": [{"uri": "a", "colour": "red"}]}, "unknown"),
        ({"sources": [{"uri": "a"}], "model": {"conf": 1.5}}, "conf"),
        ({"sources": [{"uri": "a"}], "model": {"imgsz": 650}}, "multiple of 32"),
        ({"sources": [{"uri": "a"}], "model": {"wieghts": "x"}}, "unknown"),
        ({"sources": [{"uri": "a"}], "tracker": {"type": "sort"}}, "tracker"),
        ({"sources": [{"uri": "a", "anchor": "top"}]}, "anchor"),
    ],
)
def test_invalid_configs(raw, msg):
    with pytest.raises(ConfigError, match=msg):
        parse_config(raw)


def test_missing_file(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")


def test_line_counting_options(tmp_path):
    raw = {
        "sources": [
            {
                "uri": "a",
                "lines": [
                    {"p1": [0, 0], "p2": [9, 9], "cooldown_frames": 15, "link_radius_px": 40, "link_max_gap_frames": 20}
                ],
            }
        ]
    }
    ln = parse_config(raw).sources[0].lines[0]
    assert (ln.cooldown_frames, ln.link_radius_px, ln.link_max_gap_frames) == (15, 40.0, 20)
    raw["sources"][0]["lines"][0]["cooldown_frames"] = -1
    with pytest.raises(ConfigError, match=">= 0"):
        parse_config(raw)


def test_counting_section():
    src = [{"uri": "v.mp4", "lines": [{"p1": [0, 0], "p2": [1, 1]}]}]
    cfg = parse_config({"sources": src, "counting": {"stitch": {"delay_frames": 45}}})
    assert cfg.counting.mode == "body" and cfg.counting.stitch == {"delay_frames": 45}
    head = {"mode": "head"}
    assert parse_config({"sources": src, "model": {"classes": [0, 1]}, "counting": head}).counting.mode == "head"
    with pytest.raises(ConfigError, match="model.classes"):
        parse_config({"sources": src, "counting": head})
    with pytest.raises(ConfigError, match="bogus"):
        parse_config({"sources": src, "counting": {"stitch": {"bogus": 1}}})
