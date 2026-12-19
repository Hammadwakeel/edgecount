#!/usr/bin/env python3
"""Counting accuracy on MOT17 static sequences: EdgeCount counts vs counts derived from GT tracks.

Protocol (fixed before running any detector, see configs/mot17/lines.yaml):
  * one counting line per sequence, placed across the dominant walking direction;
  * ground truth: MOT17 gt.txt rows with class 1 (pedestrian) and the 'consider' flag 1, at every
    annotated frame (GT boxes include occluded people); the bottom-centre of each GT box is fed to
    the SAME LineCounter (same hysteresis) that EdgeCount uses, giving true in/out counts;
  * prediction: `edgecount run` on the sequence's img1/ frames with the given weights; its
    summary.json holds the in/out counts;
  * accuracy per direction = 1 - |pred - true| / true; total = in + out;
    overall = 1 - sum(|pred - true|) / sum(true) over all sequences and both directions.
"""

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from edgecount.config import LineConfig  # noqa: E402
from edgecount.counter import LineCounter  # noqa: E402


def seqinfo(seq_dir: Path) -> dict:
    info = {}
    for line in (seq_dir / "seqinfo.ini").read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            info[k.strip().lower()] = v.strip()
    return info


def gt_counts(seq_dir: Path, line: LineConfig, max_age: int, min_vis: float = 0.25) -> dict:
    """True in/out counts; ``vis_*`` only counts crossings where the person's MOT visibility at the
    crossing frame is >= ``min_vis`` (post-hoc secondary metric, see README)."""
    per_frame = defaultdict(list)
    ids = set()
    vis_of = {}
    for row in (seq_dir / "gt" / "gt.txt").read_text().splitlines():
        f, tid, x, y, w, h, flag, cls, vis = row.split(",")[:9]
        if int(float(cls)) != 1 or int(float(flag)) != 1:
            continue
        x, y, w, h = float(x), float(y), float(w), float(h)
        per_frame[int(f)].append((int(tid), (x + w / 2.0, y + h)))
        vis_of[(int(f), int(tid))] = float(vis)
        ids.add(int(tid))
    lc = LineCounter(line, max_age_frames=max_age)
    vis_counts = {"in": 0, "out": 0}
    for f in sorted(per_frame):
        for ev in lc.update(f, per_frame[f]):
            if vis_of[(f, ev.track_id)] >= min_vis:
                vis_counts[ev.direction] += 1
    return {
        "in": lc.count_in,
        "out": lc.count_out,
        "gt_tracks": len(ids),
        "vis_in": vis_counts["in"],
        "vis_out": vis_counts["out"],
    }


def acc(pred: int, true: int):
    return None if true == 0 else round(1.0 - abs(pred - true) / true, 4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/MOT17/train")
    ap.add_argument("--lines", default="configs/mot17/lines.yaml")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tag", required=True, help="name used in output files, e.g. int8")
    ap.add_argument("--out", default="results/raw")
    ap.add_argument("--video", action="store_true", help="also write annotated videos")
    ap.add_argument("--imgsz", type=int, default=640, help="detector input size (.pt/.onnx only; engines are fixed)")
    ap.add_argument("--reuse", action="store_true", help="reuse an existing run's summary.json (recount GT only)")
    ap.add_argument("--sequences", nargs="*", default=None, help="subset of sequences (default: all in --lines)")
    a = ap.parse_args()

    spec = yaml.safe_load(Path(a.lines).read_text())
    rows = []
    for seq, s in spec["sequences"].items():
        if a.sequences and seq not in a.sequences:
            continue
        d = Path(a.data) / seq
        info = seqinfo(d)
        W, H, fps = int(info["imwidth"]), int(info["imheight"]), float(info["framerate"])
        p1 = (s["p1"][0] * W, s["p1"][1] * H)
        p2 = (s["p2"][0] * W, s["p2"][1] * H)
        hyst = float(spec.get("hysteresis_px", 0))
        line = LineConfig("line", p1, p2, hyst)
        max_age = int(fps * 3)  # same as the pipeline's LineCounter
        true = gt_counts(d, line, max_age)

        run_dir = Path(a.out) / f"mot17_{a.tag}" / seq
        cfg = {
            "model": {"weights": a.weights, "imgsz": a.imgsz, "conf": spec.get("conf", 0.1), "classes": [0]},
            "tracker": {"type": "bytetrack"},
            "output": {"dir": str(run_dir), "save_video": bool(a.video), "state_every_s": 0},
            "sources": [
                {
                    "name": seq,
                    "uri": str(d / "img1"),
                    "coords": "pixels",
                    "lines": [{"name": "line", "p1": list(p1), "p2": list(p2), "hysteresis_px": hyst}],
                }
            ],
        }
        run_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = run_dir / "config.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        if not (a.reuse and (run_dir / "summary.json").exists()):
            subprocess.check_call([sys.executable, "-m", "edgecount", "run", "--config", str(cfg_path)])
        summ = json.loads((run_dir / "summary.json").read_text())["sources"][0]
        pred = summ["lines"]["line"]
        row = {
            "sequence": seq,
            "frames": summ["frames"],
            "fps": summ["fps"],
            "gt_tracks": true["gt_tracks"],
            "true_in": true["in"],
            "true_out": true["out"],
            "pred_in": pred["in"],
            "pred_out": pred["out"],
            "acc_in": acc(pred["in"], true["in"]),
            "acc_out": acc(pred["out"], true["out"]),
            "acc_total": acc(pred["in"] + pred["out"], true["in"] + true["out"]),
            "true_vis_in": true["vis_in"],
            "true_vis_out": true["vis_out"],
            "acc_vis_total": acc(pred["in"] + pred["out"], true["vis_in"] + true["vis_out"]),
        }
        print(json.dumps(row))
        rows.append(row)
    t = sum(r["true_in"] + r["true_out"] for r in rows)
    e = sum(abs(r["pred_in"] - r["true_in"]) + abs(r["pred_out"] - r["true_out"]) for r in rows)
    tv = sum(r["true_vis_in"] + r["true_vis_out"] for r in rows)
    ev_ = sum(abs(r["pred_in"] - r["true_vis_in"]) + abs(r["pred_out"] - r["true_vis_out"]) for r in rows)
    result = {
        "weights": a.weights,
        "tag": a.tag,
        "imgsz": a.imgsz,
        "hysteresis_px": spec.get("hysteresis_px", 0),
        "conf": spec.get("conf", 0.1),
        "sequences": rows,
        "overall_accuracy": round(1 - e / t, 4) if t else None,
        "sum_abs_error": e,
        "sum_true": t,
        "min_visibility": 0.25,
        "overall_accuracy_visible": round(1 - ev_ / tv, 4) if tv else None,
        "sum_abs_error_visible": ev_,
        "sum_true_visible": tv,
    }
    out = Path(a.out) / f"counting_mot17_{a.tag}.json"
    out.write_text(json.dumps(result, indent=2))
    print("overall", result["overall_accuracy"], "->", out)


if __name__ == "__main__":
    main()
