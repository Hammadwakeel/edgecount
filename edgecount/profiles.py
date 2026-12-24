"""Counting profiles chosen on the tuning sets (configs/tune/SELECTED.md) and their conversion to engine configs.

Frame-count settings are given for 30 fps and pixel settings for 1080p; ``engine_cfg`` / ``line_cfg`` scale
them to the stream.
"""

from __future__ import annotations

from dataclasses import replace

from .config import LineConfig, TrackerConfig
from .engine import EngineConfig
from .fusion import RelinkConfig
from .stitcher import StitchConfig

_TRK = {"track_buffer": 90, "match_thresh": 0.9, "track_low_thresh": 0.05, "new_track_thresh": 0.3}
_STITCH = {"delay_frames": 60, "max_gap_frames": 60, "motion_gate": 1.0, "ambiguity_margin": 0.2,
           "min_tracklet_frames": 10, "max_cost": 1.0}  # fmt: skip

# Frozen 2026-12 on MOT15 + MOT20 (person+head model); tracker "fastbyte" gives the same tracks as ByteTrack.
PROFILES: dict[str, dict] = {
    "body": {"mode": "body", "anchor": "bottom", "rearm_px": 200, "tracker_params": _TRK, "conf": 0.05,
             "use_appearance": False, "stitch": _STITCH, "tracker": "fastbyte"},
    "head": {"mode": "head", "anchor": "foot", "rearm_px": 200, "tracker_params": _TRK, "conf": 0.05,
             "use_appearance": False, "stitch": _STITCH, "tracker": "fastbyte"},
}  # fmt: skip

# Auto mode (scripts/tune/auto_mode.py): head mode when the median number of heads with conf >= 0.3 per frame
# over the first 10 s, per megapixel of the camera's native image, reaches the threshold (tuned at 960 px input).
AUTO_THRESHOLD_HEADS_PER_MPX = 55.19
AUTO_WINDOW_S = 10.0
AUTO_HEAD_CONF = 0.3


def engine_cfg(d: dict, k: float = 1.0) -> EngineConfig:
    """``k`` = fps / 30: frame-count parameters are given for 30 fps and scaled per stream."""
    st = dict(d["stitch"]) if d.get("stitch") else None
    rl = dict(d["relink"]) if d.get("relink") else None
    if rl and "max_gap_frames" in rl:
        rl["max_gap_frames"] = max(1, round(rl["max_gap_frames"] * k))
    if st:
        for key in ("delay_frames", "max_gap_frames", "velocity_window", "min_dead_frames"):
            if key in st:
                st[key] = max(1, round(st[key] * k))
    return EngineConfig(
        mode=d.get("mode", "body"),
        anchor=d.get("anchor", "bottom"),
        body_heads=d.get("body_heads", 6.5),
        use_appearance=d.get("use_appearance", True),
        stitch=StitchConfig(**st) if st else None,
        relink=RelinkConfig(**rl) if rl else None,
        bind_votes=d.get("bind_votes", 3),
        tracker=TrackerConfig(type=d.get("tracker", "bytetrack"), params=d.get("tracker_params", {})),
    )


def line_cfg(d: dict, base: LineConfig, k: float, frame_h: int) -> LineConfig:
    """Counter settings of profile ``d`` applied to a line (``rearm_px`` is given for 1080p)."""
    return replace(
        base,
        hysteresis_px=d.get("hysteresis_px", 5.0),
        cooldown_frames=round(d.get("cooldown_frames", 0) * k),
        link_radius_px=d.get("link_radius_px", 0.0),
        link_max_gap_frames=max(1, round(d.get("link_max_gap", 30) * k)),
        count_once=d.get("count_once", False),
        rearm_px=d.get("rearm_px", 0.0) * frame_h / 1080.0,
    )
