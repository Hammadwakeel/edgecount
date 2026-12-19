#!/usr/bin/env python3
"""Build results/summary.md from the raw logs in results/raw (stdlib only).

Every number in the README comes from this file. Inputs:
  env_host.txt, env_container.json                 hardware/software record
  bench_<tag>/summary.json + tegrastats_<tag>.log  FPS, latency, power per engine / stream count
  tegrastats_idle.log                              idle board power baseline
  coco_map_<model>.json                            COCO mAP (scripts/coco/eval_map.py)
  counting_mot17_<tag>.json                        counting accuracy (scripts/mot/count_eval.py)
  export_log.json                                  engine build times/sizes
"""

from __future__ import annotations

import json
import re
import statistics
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
TEGRA_RE = re.compile(r"^(\d\d-\d\d-\d{4} \d\d:\d\d:\d\d) .*?GR3D_FREQ (\d+)%.*?VDD_IN (\d+)mW")
RAM_RE = re.compile(r"RAM (\d+)/(\d+)MB")
ENGINE_LABEL = {
    "pt": "PyTorch FP32 (yolo11n.pt)",
    "onnx": "ONNX Runtime (yolo11n.onnx)",
    "fp16": "TensorRT FP16 engine",
    "int8": "TensorRT INT8 engine",
}


def host_env() -> dict:
    p = RAW / "env_host.txt"
    env = {}
    if p.exists():
        for line in p.read_text().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                env[k] = v.strip()
    return env


def tz_offset(env: dict) -> timezone:
    off = env.get("tz_offset", "+0000")
    sign = -1 if off.startswith("-") else 1
    return timezone(sign * timedelta(hours=int(off[1:3]), minutes=int(off[3:5])))


def tegra(path: Path, tz: timezone, t0: float | None = None, t1: float | None = None) -> dict | None:
    if not path.exists():
        return None
    p, g, ram = [], [], []
    for line in path.read_text().splitlines():
        m = TEGRA_RE.search(line)
        if not m:
            continue
        ts = datetime.strptime(m.group(1), "%m-%d-%Y %H:%M:%S").replace(tzinfo=tz).timestamp()
        # tegrastats stamps to the second: keep samples whose second overlaps the window
        if t0 is not None and (ts + 1 <= t0 or ts > t1):
            continue
        p.append(int(m.group(3)))
        g.append(int(m.group(2)))
        r = RAM_RE.search(line)
        if r:
            ram.append(int(r.group(1)))
    if not p:
        return None
    return {
        "n": len(p),
        "vdd_in_mean_w": statistics.mean(p) / 1000,
        "vdd_in_max_w": max(p) / 1000,
        "gpu_util_mean": statistics.mean(g),
        "ram_max_mb": max(ram) if ram else None,
    }


def f(x, nd=1):
    return "n/a" if x is None else f"{x:.{nd}f}"


def bench_section(env: dict) -> list[str]:
    tz = tz_offset(env)
    idle = tegra(RAW / "tegrastats_idle.log", tz)
    out = ["## Throughput, latency and power (Jetson)", ""]
    out.append(
        "Headless analytics mode: decode (OpenCV/FFmpeg, CPU) -> YOLO11n 640 px -> ByteTrack -> line counter. "
        "No drawing, no video encoding. Clip: 1920x1080 mall atrium (Pexels 20597684), warm-up "
        "frames excluded. `e2e` = predict() (letterbox + inference + NMS) + tracking + counting per frame; "
        "FPS = frames / wall time of the processing loop incl. decode. Power = mean VDD_IN (whole board) "
        "from tegrastats at 200 ms, restricted to the processing window."
    )
    out.append("")
    if idle:
        out.append(f"Idle board power before the runs: {f(idle['vdd_in_mean_w'], 2)} W (n={idle['n']} samples).")
        out.append("")
    out.append(
        "| Run | Streams | Frames/stream | FPS per stream | Aggregate FPS | e2e p50 (ms) | e2e p95 (ms) | "
        "infer p50 (ms) | Board power (W) | Energy (mJ/frame) | GPU util (%) | RAM max (MB) |"
    )
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    rows = []
    for d in sorted(RAW.glob("bench_*")):
        sp = d / "summary.json"
        if not sp.exists():
            continue
        s = json.loads(sp.read_text())
        srcs = s["sources"]
        if not srcs:
            continue
        tag = d.name[len("bench_") :]
        n = len(srcs)
        t0 = min(x["t_start_epoch"] for x in srcs)
        t1 = max(x["t_end_epoch"] for x in srcs)
        pw = tegra(RAW / f"tegrastats_{tag}.log", tz, t0, t1)
        infer = []
        for x in srcs:
            tp = d / f"timings_{x['source']}.csv"
            if tp.exists():
                lines = tp.read_text().splitlines()[1:]
                infer += [float(r.split(",")[3]) for r in lines]
        infer_p50 = statistics.median(infer) if infer else None
        agg = s["aggregate_fps"]
        per = statistics.mean(x["fps"] for x in srcs)
        p50 = statistics.mean(x["e2e_ms_p50"] for x in srcs)
        p95 = statistics.mean(x["e2e_ms_p95"] for x in srcs)
        energy = (pw["vdd_in_mean_w"] * 1000 / agg) if pw and agg else None
        kind = tag.split("_", 1)[1]
        label = ENGINE_LABEL.get(kind, srcs[0]["engine"])
        if kind == "best":
            label = srcs[0]["engine"]
        rows.append(
            (
                n,
                tag,
                f"| {label} | {n} | {srcs[0]['frames']} | {f(per)} | {f(agg)} | {f(p50)} | {f(p95)} | "
                f"{f(infer_p50)} | {f(pw and pw['vdd_in_mean_w'], 2)} | {f(energy, 0)} | "
                f"{f(pw and pw['gpu_util_mean'], 0)} | {pw and pw['ram_max_mb']} |",
            )
        )
    order = {"pt": 0, "onnx": 1, "fp16": 2, "int8": 3}
    rows.sort(key=lambda r: (r[0], order.get(r[1].split("_", 1)[1], 9)))
    out += [r[2] for r in rows]
    out.append("")
    out.append(
        "`infer p50` is Ultralytics' own inference-only timer (excludes letterbox and NMS). "
        "With several streams, FPS per stream and latency are means over streams; e2e latency grows "
        "because streams share one GPU."
    )
    out.append("")
    return out


def map_section() -> list[str]:
    files = sorted(RAW.glob("coco_map_*.json"))
    if not files:
        return []
    out = ["## Detection accuracy: INT8 vs FP16 vs PyTorch (COCO val2017)", ""]
    rs = [json.loads(p.read_text()) for p in files]
    out.append(
        "Ultralytics validator, imgsz 640, batch 1, conf 0.001, IoU 0.7, rect=False, on the 4700 COCO val2017 "
        "images listed in data/coco/eval.txt (34,090 labelled instances), i.e. the images NOT used for INT8 "
        "calibration (the other 300 were the calibration set). Person = COCO class 0."
    )
    out.append("")
    out.append("| Model | Person AP50-95 | Person AP50 | All-class mAP50-95 | All-class mAP50 |")
    out.append("|---|---|---|---|---|")
    order = {"yolo11n": 0, "yolo11n_fp16": 1, "yolo11n_int8": 2}
    rs.sort(key=lambda r: order.get(Path(r["model"]).stem, 9))
    base = {}
    for r in rs:
        stem = Path(r["model"]).stem
        out.append(
            f"| {r['model']} | {r['person']['AP50_95']:.4f} | {r['person']['AP50']:.4f} | "
            f"{r['all_classes']['mAP50_95']:.4f} | {r['all_classes']['mAP50']:.4f} |"
        )
        base[stem] = r
    if "yolo11n_fp16" in base and "yolo11n_int8" in base:
        a, b = base["yolo11n_fp16"], base["yolo11n_int8"]
        dp = (b["person"]["AP50_95"] - a["person"]["AP50_95"]) * 100
        dm = (b["all_classes"]["mAP50_95"] - a["all_classes"]["mAP50_95"]) * 100
        out.append("")
        out.append(f"INT8 minus FP16: person AP50-95 {dp:+.2f} points, all-class mAP50-95 {dm:+.2f} points.")
    out.append("")
    return out


def counting_section() -> list[str]:
    files = sorted(RAW.glob("counting_mot17_*.json"))
    if not files:
        return []
    out = ["## Counting accuracy (MOT17 static-camera training sequences)", ""]
    out.append(
        "True in/out counts come from the MOT17 ground-truth tracks (pedestrians, consider-flag 1) "
        "run through the same line counter; predictions are EdgeCount's counts on the raw frames. "
        "Accuracy = 1 - |pred - true| / true; overall = 1 - sum|error| / sum(true) over all sequences "
        "and both directions (per-direction accuracy is shown clamped at 0% when the error exceeds the true "
        "count). Lines: configs/mot17/lines.yaml (fixed before any run). Pipeline FPS here includes JPEG "
        "decoding of the MOT image folders. Runs tagged *_ablation are diagnostics on the same 3 sequences "
        "(not a held-out result)."
    )
    out.append("")
    for p in files:
        r = json.loads(p.read_text())
        out.append(
            f"### {r['tag']}: `{r['weights']}` at {r.get('imgsz', 640)} px "
            f"(hysteresis {r['hysteresis_px']} px, conf {r['conf']})"
        )
        out.append("")
        out.append(
            "| Sequence | Frames | GT tracks | True in | Pred in | True out | Pred out | Acc in | Acc out | "
            "Acc total | Pipeline FPS |"
        )
        out.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for s in r["sequences"]:
            pct = lambda v: "n/a" if v is None else f"{max(0.0, v) * 100:.1f}%"  # noqa: E731
            out.append(
                f"| {s['sequence']} | {s['frames']} | {s['gt_tracks']} | {s['true_in']} | {s['pred_in']} | "
                f"{s['true_out']} | {s['pred_out']} | {pct(s['acc_in'])} | {pct(s['acc_out'])} | "
                f"{pct(s['acc_total'])} | {s['fps']:.1f} |"
            )
        out.append(
            f"| **Overall** | | | | | | | | | **{r['overall_accuracy'] * 100:.1f}%** "
            f"({r['sum_abs_error']} errors / {r['sum_true']} crossings) | |"
        )
        if r.get("overall_accuracy_visible") is not None:
            vis = ", ".join(f"{s['sequence'][6:8]}: {s['true_vis_in']}/{s['true_vis_out']}" for s in r["sequences"])
            out.append("")
            out.append(
                f"Secondary (post-hoc) metric, GT crossings where the person is >= {r['min_visibility']:.0%} visible "
                f"at the crossing frame (true in/out per sequence: {vis}): overall "
                f"**{r['overall_accuracy_visible'] * 100:.1f}%** ({r['sum_abs_error_visible']} errors / "
                f"{r['sum_true_visible']} crossings)."
            )
        out.append("")
    return out


def export_section() -> list[str]:
    p = RAW / "export_log.json"
    if not p.exists():
        return []
    d = json.loads(p.read_text())
    out = ["## Engine builds", "", "| Artifact | Build time (s) | Size (MB) |", "|---|---|---|"]
    for k, v in d.items():
        out.append(f"| {k}: {v['file']} | {v['seconds']} | {v['size_mb']} |")
    out.append("")
    return out


def main() -> None:
    env = host_env()
    lines = [
        "# EdgeCount results summary",
        "",
        "Generated by `python scripts/make_summary.py` from the files in `results/raw/`. Do not edit by hand.",
        "",
    ]
    lines.append("## Hardware and software")
    lines.append("")
    for k in ("model", "l4t", "nvpmodel", "image"):
        if k in env:
            lines.append(f"- {k}: `{env[k]}`")
    ce = RAW / "env_container.json"
    if ce.exists():
        txt = ce.read_text(encoding="utf-8")
        c = json.loads(txt[txt.index("{") :])  # Ultralytics may print a banner first
        lines.append("- container: " + ", ".join(f"{k} `{v}`" for k, v in c.items() if k != "sources"))
    lines.append("")
    lines += bench_section(env)
    lines += map_section()
    lines += counting_section()
    lines += export_section()
    (ROOT / "results" / "summary.md").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
