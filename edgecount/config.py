"""YAML configuration: model, tracker, output and per-source lines/zones.

Coordinates of lines and zones are pixels by default. Set ``coords: normalized`` on a
source to give them as fractions of the frame width/height (0..1); they are converted
to pixels once the frame size is known (see :meth:`SourceConfig.resolved`).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised for an invalid configuration file."""


@dataclass(frozen=True)
class LineConfig:
    name: str
    p1: tuple[float, float]
    p2: tuple[float, float]
    # A crossing only registers once the anchor is at least this far (px) on the new side.
    hysteresis_px: float = 0.0
    # Swap the meaning of in/out without redrawing the line.
    invert: bool = False
    # A track id may count again only after this many frames (suppresses out/in/out jitter).
    cooldown_frames: int = 0
    # Fragment linking: a new track born within this radius (px) of where a track was lost at most
    # link_max_gap_frames ago inherits that track's side, so ID switches do not lose crossings. 0 = off.
    link_radius_px: float = 0.0
    link_max_gap_frames: int = 30
    # Count each track at most once (its first crossing): ID swaps and jitter near the line then cannot
    # add back-and-forth counts. Pairs well with tracklet stitching, which keeps one id per person.
    count_once: bool = False
    # After a crossing, the same track counts again only once it has been at least this far (px) from
    # the line: identity swaps and jitter flip sides close to the line, people who really turn back walk
    # away first. 0 = off.
    rearm_px: float = 0.0


@dataclass(frozen=True)
class ZoneConfig:
    name: str
    polygon: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class SourceConfig:
    name: str
    uri: str
    lines: tuple[LineConfig, ...] = ()
    zones: tuple[ZoneConfig, ...] = ()
    coords: str = "pixels"  # "pixels" | "normalized"
    anchor: str = "bottom"  # point of the box used for counting: "bottom" (feet) | "center" | "head"
    loop: bool = False
    realtime: bool = False  # file sources: pace to the source fps and drop late frames
    fps: float | None = None  # override the fps reported by the source
    use_gstreamer: bool = True  # RTSP: try a Jetson hardware-decode GStreamer pipeline first
    heatmap_cell: int = 8  # heatmap grid cell size in pixels

    def resolved(self, width: int, height: int) -> SourceConfig:
        """Return a copy with all coordinates in pixels for a ``width`` x ``height`` frame."""
        if self.coords == "pixels":
            return self

        def px(p: tuple[float, float]) -> tuple[float, float]:
            return (p[0] * width, p[1] * height)

        lines = tuple(replace(ln, p1=px(ln.p1), p2=px(ln.p2)) for ln in self.lines)
        zones = tuple(replace(z, polygon=tuple(px(p) for p in z.polygon)) for z in self.zones)
        return replace(self, lines=lines, zones=zones, coords="pixels")


@dataclass(frozen=True)
class ModelConfig:
    weights: str = "yolo11n.pt"  # .pt (PyTorch), .onnx, or .engine (TensorRT)
    imgsz: int = 640
    # Low on purpose: ByteTrack also associates low-score boxes (track_low_thresh 0.1); new tracks
    # still need new_track_thresh (0.25). This matches Ultralytics' own model.track() default.
    conf: float = 0.1
    iou: float = 0.7
    classes: tuple[int, ...] = (0,)  # COCO class 0 = person
    device: str = "0"
    half: bool = False  # FP16 for PyTorch weights (engines carry their own precision)


@dataclass(frozen=True)
class TrackerConfig:
    type: str = "bytetrack"  # "bytetrack" | "botsort" (Ultralytics) | "fastbyte" (vectorised ByteTrack)
    config: str | None = None  # optional path to a custom Ultralytics tracker YAML
    # Overrides of tracker YAML keys, e.g. {track_buffer: 60, match_thresh: 0.85, track_low_thresh: 0.05}
    params: dict = field(default_factory=dict)


@dataclass(frozen=True)
class CountingConfig:
    """What is counted and how trajectories are cleaned before the line test (see engine.py)."""

    mode: str = "body"  # "body": person boxes | "head": heads linked to bodies | "fused": both, one identity
    person_class: int = 0
    head_class: int = 1  # only used in head mode (needs a person+head detector, model.classes [0, 1])
    body_heads: float = 6.5  # head mode: foot point = head bottom + body_heads * head height if no body
    use_appearance: bool = True  # HSV torso embedding in the stitching cost
    # Tracklet stitching (delayed re-linking, adds delay_frames of count latency); null = off.
    # Keys of edgecount.stitcher.StitchConfig, e.g. {delay_frames: 60, max_gap_frames: 60}
    stitch: dict | None = None
    # Appearance-gated online relinking (edgecount.fusion.RelinkConfig keys), null = off
    relink: dict | None = None
    bind_votes: int = 3
    anchor: str | None = None  # head / fused modes: "foot" (default) | "head"; body mode uses the source anchor


@dataclass(frozen=True)
class OutputConfig:
    dir: str = "runs/edgecount"
    save_video: bool = True
    draw_heatmap: bool = True
    events_csv: bool = True
    events_jsonl: bool = True
    state_every_s: float = 1.0  # how often state.json / heatmap PNGs are refreshed
    video_codec: str = "auto"  # "auto" (ffmpeg libx264 if present, else mp4v) | "mp4v"


@dataclass(frozen=True)
class AppConfig:
    sources: tuple[SourceConfig, ...]
    model: ModelConfig = field(default_factory=ModelConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    counting: CountingConfig = field(default_factory=CountingConfig)
    output: OutputConfig = field(default_factory=OutputConfig)


LINE_KEYS = {
    "name",
    "p1",
    "p2",
    "hysteresis_px",
    "invert",
    "cooldown_frames",
    "link_radius_px",
    "link_max_gap_frames",
    "count_once",
    "rearm_px",
}


def _point(value: Any, where: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ConfigError(f"{where}: expected [x, y], got {value!r}")
    try:
        return (float(value[0]), float(value[1]))
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{where}: coordinates must be numbers, got {value!r}") from exc


def _only_keys(d: dict, allowed: set[str], where: str) -> None:
    unknown = set(d) - allowed
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {sorted(unknown)}; allowed {sorted(allowed)}")


def _section(raw: dict, cls, key: str):
    data = raw.get(key) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"'{key}' must be a mapping")
    allowed = set(cls.__dataclass_fields__)
    _only_keys(data, allowed, key)
    if "classes" in data:
        data = {**data, "classes": tuple(int(c) for c in data["classes"])}
    if "device" in data:
        data = {**data, "device": str(data["device"])}
    return cls(**data)


def parse_config(raw: dict) -> AppConfig:
    """Validate a config mapping (as loaded from YAML) and build an :class:`AppConfig`."""
    if not isinstance(raw, dict):
        raise ConfigError("config root must be a mapping")
    _only_keys(raw, {"sources", "model", "tracker", "counting", "output"}, "config")
    sources_raw = raw.get("sources")
    if not sources_raw or not isinstance(sources_raw, list):
        raise ConfigError("'sources' must be a non-empty list")

    sources: list[SourceConfig] = []
    seen: set[str] = set()
    src_keys = set(SourceConfig.__dataclass_fields__)
    for i, s in enumerate(sources_raw):
        where = f"sources[{i}]"
        if not isinstance(s, dict):
            raise ConfigError(f"{where} must be a mapping")
        _only_keys(s, src_keys, where)
        name = str(s.get("name") or f"cam{i}")
        if name in seen:
            raise ConfigError(f"{where}: duplicate source name '{name}'")
        seen.add(name)
        if "uri" not in s:
            raise ConfigError(f"{where}: 'uri' is required (file path, RTSP URL, image folder or camera index)")
        coords = s.get("coords", "pixels")
        if coords not in ("pixels", "normalized"):
            raise ConfigError(f"{where}: coords must be 'pixels' or 'normalized'")
        anchor = s.get("anchor", "bottom")
        if anchor not in ("bottom", "center", "head"):
            raise ConfigError(f"{where}: anchor must be 'bottom', 'center' or 'head'")

        lines = []
        line_names: set[str] = set()
        for j, ln in enumerate(s.get("lines") or []):
            lw = f"{where}.lines[{j}]"
            if not isinstance(ln, dict):
                raise ConfigError(f"{lw} must be a mapping")
            _only_keys(ln, LINE_KEYS, lw)
            lname = str(ln.get("name") or f"line{j}")
            if lname in line_names:
                raise ConfigError(f"{lw}: duplicate line name '{lname}'")
            line_names.add(lname)
            p1, p2 = _point(ln.get("p1"), f"{lw}.p1"), _point(ln.get("p2"), f"{lw}.p2")
            if p1 == p2:
                raise ConfigError(f"{lw}: p1 and p2 must differ")
            hyst = float(ln.get("hysteresis_px", 0.0))
            if hyst < 0:
                raise ConfigError(f"{lw}: hysteresis_px must be >= 0")
            extra = {k: ln[k] for k in ("cooldown_frames", "link_max_gap_frames") if k in ln}
            if any(int(v) < 0 for v in extra.values()) or float(ln.get("link_radius_px", 0)) < 0:
                raise ConfigError(f"{lw}: cooldown/link values must be >= 0")
            lines.append(
                LineConfig(
                    lname,
                    p1,
                    p2,
                    hyst,
                    bool(ln.get("invert", False)),
                    **{k: int(v) for k, v in extra.items()},
                    link_radius_px=float(ln.get("link_radius_px", 0.0)),
                    count_once=bool(ln.get("count_once", False)),
                    rearm_px=float(ln.get("rearm_px", 0.0)),
                )
            )

        zones = []
        for j, z in enumerate(s.get("zones") or []):
            zw = f"{where}.zones[{j}]"
            if not isinstance(z, dict):
                raise ConfigError(f"{zw} must be a mapping")
            _only_keys(z, {"name", "polygon"}, zw)
            poly = z.get("polygon") or []
            if len(poly) < 3:
                raise ConfigError(f"{zw}: polygon needs at least 3 points")
            zones.append(ZoneConfig(str(z.get("name") or f"zone{j}"), tuple(_point(p, f"{zw}.polygon") for p in poly)))

        if coords == "normalized":
            for ln in lines:
                for p in (ln.p1, ln.p2):
                    if not all(0.0 <= c <= 1.0 for c in p):
                        raise ConfigError(f"{where}: normalized coordinates must be within [0, 1]")
            for z in zones:
                for p in z.polygon:
                    if not all(0.0 <= c <= 1.0 for c in p):
                        raise ConfigError(f"{where}: normalized coordinates must be within [0, 1]")

        cell = int(s.get("heatmap_cell", 8))
        if cell < 1:
            raise ConfigError(f"{where}: heatmap_cell must be >= 1")
        fps = s.get("fps")
        sources.append(
            SourceConfig(
                name=name,
                uri=str(s["uri"]),
                lines=tuple(lines),
                zones=tuple(zones),
                coords=coords,
                anchor=anchor,
                loop=bool(s.get("loop", False)),
                realtime=bool(s.get("realtime", False)),
                fps=float(fps) if fps is not None else None,
                use_gstreamer=bool(s.get("use_gstreamer", True)),
                heatmap_cell=cell,
            )
        )

    model = _section(raw, ModelConfig, "model")
    tracker = _section(raw, TrackerConfig, "tracker")
    if not isinstance(tracker.params, dict):
        raise ConfigError("tracker.params must be a mapping")
    if tracker.type not in ("bytetrack", "botsort", "fastbyte"):
        raise ConfigError("tracker.type must be 'bytetrack', 'botsort' or 'fastbyte'")
    counting = _section(raw, CountingConfig, "counting")
    if counting.mode not in ("body", "head", "fused"):
        raise ConfigError("counting.mode must be 'body', 'head' or 'fused'")
    if counting.relink is not None:
        if not isinstance(counting.relink, dict):
            raise ConfigError("counting.relink must be a mapping or null")
        from .fusion import RelinkConfig

        _only_keys(counting.relink, set(RelinkConfig.__dataclass_fields__), "counting.relink")
    if counting.stitch is not None:
        if not isinstance(counting.stitch, dict):
            raise ConfigError("counting.stitch must be a mapping or null")
        from .stitcher import StitchConfig

        _only_keys(counting.stitch, set(StitchConfig.__dataclass_fields__), "counting.stitch")
    if counting.mode in ("head", "fused") and not {counting.person_class, counting.head_class} <= set(model.classes):
        raise ConfigError("counting.mode 'head' needs model.classes to include person_class and head_class")
    output = _section(raw, OutputConfig, "output")
    if not (0.0 < model.conf < 1.0):
        raise ConfigError("model.conf must be in (0, 1)")
    if model.imgsz % 32:
        raise ConfigError("model.imgsz must be a multiple of 32")
    return AppConfig(sources=tuple(sources), model=model, tracker=tracker, counting=counting, output=output)


def load_config(path: str | Path, overrides: dict | None = None) -> AppConfig:
    """Load and validate a YAML config file. ``overrides`` are merged per top-level section."""
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"config file not found: {p}")
    with p.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    for section, values in (overrides or {}).items():
        if isinstance(values, dict):
            raw[section] = {**(raw.get(section) or {}), **values}
        else:
            raw[section] = values
    return parse_config(raw)
