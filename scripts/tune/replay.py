#!/usr/bin/env python3
"""Replay cached detections through CountingEngine configurations and score counts against GT.

Ground-truth counts: GT tracks (MOT format) through the same LineCounter, anchored at the feet
(body GT, e.g. MOT17/MOT15) or at the head centre (head GT, HT21), per the spec's ``gt_anchor``.
Accuracy = 1 - sum|pred - true| / sum(true) over sequences and directions.
"""

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from edgecount.config import LineConfig, TrackerConfig  # noqa: E402
from edgecount.counter import LineCounter  # noqa: E402
from edgecount.engine import CountingEngine, EngineConfig  # noqa: E402
from edgecount.fusion import RelinkConfig  # noqa: E402
from edgecount.stitcher import StitchConfig  # noqa: E402


def load_gt(path: Path, anchor: str, fmt: str = "mot17"):
    per_frame = defaultdict(list)
    for row in path.read_text().splitlines():
        c = row.split(",")
        f, tid, x, y, w, h = int(float(c[0])), int(float(c[1])), *map(float, c[2:6])
        if fmt == "mot17":
            if int(float(c[6])) != 1 or int(float(c[7])) != 1:  # MOT17/20: consider flag + pedestrian
                continue
        pt = (x + w / 2, y + h) if anchor == "foot" else (x + w / 2, y + h / 2)
        per_frame[f].append((tid, pt))
    return per_frame


def line_of(s, size):
    H, W = size
    return LineConfig("line", (s["p1"][0] * W, s["p1"][1] * H), (s["p2"][0] * W, s["p2"][1] * H), 0.0)


def engine_cfg(d: dict, k: float = 1.0) -> EngineConfig:
    """``k`` = fps / 30: frame-count parameters are given for 30 fps and scaled per sequence."""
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


def run_one(cfg: dict, spec: dict, dets_dir: Path, gt_cache: dict, mot_out: Path | None = None):
    rows, err, tot = [], 0, 0
    for seq, s in spec["sequences"].items():
        z = np.load(dets_dir / f"{seq}.npz")
        size = tuple(int(v) for v in z["size"])
        fps = float(s.get("fps", 30))
        k = fps / 30.0  # frame-count settings are given for 30 fps
        base = line_of(s, size)
        ln = replace(
            base,
            hysteresis_px=cfg.get("hysteresis_px", 5.0),
            cooldown_frames=round(cfg.get("cooldown_frames", 0) * k),
            link_radius_px=cfg.get("link_radius_px", 0.0),
            link_max_gap_frames=max(1, round(cfg.get("link_max_gap", 30) * k)),
            count_once=cfg.get("count_once", False),
            rearm_px=cfg.get("rearm_px", 0.0) * size[0] / 1080.0,  # given for 1080p, scaled to the frame
        )
        if seq not in gt_cache:
            gl = replace(base, hysteresis_px=5.0)
            lc = LineCounter(gl, max_age_frames=int(fps * 3))
            gt = load_gt(
                Path(s["gt"]) if "gt" in s else Path(spec.get("root", "data/MOT17/train")) / seq / "gt" / "gt.txt",
                s.get("gt_anchor", spec.get("gt_anchor", "foot")),
                s.get("gt_format", spec.get("gt_format", "mot17")),
            )
            for f in sorted(gt):
                lc.update(f, gt[f])
            gt_cache[seq] = (lc.count_in, lc.count_out)
        t_in, t_out = gt_cache[seq]
        ecfg = {**cfg, "anchor": spec["det_anchor"]} if "det_anchor" in spec else cfg  # e.g. head GT (HT21)
        eng = CountingEngine(engine_cfg(ecfg, k), (ln,), fps)
        off, xyxy, conf, cls, emb = z["offsets"], z["xyxy"], z["conf"], z["cls"], z["emb"].astype(np.float32)
        conf_min = cfg.get("conf", 0.1)
        mot_rows = []
        for i in range(len(off) - 1):
            sl = slice(off[i], off[i + 1])
            keep = conf[sl] >= conf_min
            r = eng.step(i + 1, xyxy[sl][keep], conf[sl][keep], cls[sl][keep], None, emb[sl][keep])
            if mot_out is not None:
                mot_rows += [(i + 1, int(g), *map(float, t[:4]), float(t[5])) for g, t in r.body_boxes]
        eng.finish()
        if mot_out is not None:  # MOTChallenge format, ids after stitching (final global ids)
            gid = eng.stitcher.gid if eng.stitcher else (lambda t: t)
            mot_out.mkdir(parents=True, exist_ok=True)
            with (mot_out / f"{seq}.txt").open("w") as fh:
                for f, tid, x1, y1, x2, y2, sc in mot_rows:
                    fh.write(f"{f},{gid(tid)},{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},{sc:.3f},-1,-1,-1\n")
        c = eng.counters[0]
        e = abs(c.count_in - t_in) + abs(c.count_out - t_out)
        err, tot = err + e, tot + t_in + t_out
        links = len(eng.stitcher.links) if eng.stitcher else 0
        rows.append({"seq": seq, "true": [t_in, t_out], "pred": [c.count_in, c.count_out], "err": e, "links": links})
    return {"acc": round(1 - err / tot, 4) if tot else None, "err": err, "true": tot, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--dets", required=True, help="data/dets/<tag>")
    ap.add_argument("--grid", required=True, help="json file: list of {name, ...engine/counter settings}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mot-out", default=None, help="also write MOT-format tracks to <dir>/<config>/<seq>.txt")
    a = ap.parse_args()
    spec = yaml.safe_load(Path(a.spec).read_text())
    grid = json.loads(Path(a.grid).read_text())
    cache, results = {}, []
    for cfg in grid:
        mo = Path(a.mot_out) / cfg["name"] if a.mot_out else None
        r = run_one(cfg, spec, Path(a.dets), cache, mo)
        r["cfg"] = cfg
        results.append(r)
        print(
            f"{r['acc']} err {r['err']}/{r['true']}  {cfg.get('name')}  "
            + " ".join(f"{x['seq'][-8:]}:{x['pred']}/{x['true']}" for x in r["rows"])
        )
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
