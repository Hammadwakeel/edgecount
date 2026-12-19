"""HOTA / IDF1 / MOTA for MOT-format tracker outputs with TrackEval (MIT licence).

TrackEval is cloned at a pinned commit into data/TrackEval (not committed). Example:

    python3 scripts/eval/run_trackeval.py --tracks results/trackeval/tracks --seqs MOT17-02-FRCNN MOT17-04-FRCNN \
        MOT17-09-FRCNN --out results/raw/trackeval_mot17.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/JonathonLuiten/TrackEval.git"
COMMIT = "12c8791b303e0a0b50f753af204249e622d0281a"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", required=True, help="dir with one sub-dir per tracker config, each <seq>.txt")
    ap.add_argument("--seqs", nargs="+", required=True)
    ap.add_argument("--gt-root", default="data/MOT17/train")
    ap.add_argument("--work", default="data/trackeval_work")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    te = Path("data/TrackEval")
    if not te.exists():
        subprocess.run(["git", "clone", "-q", REPO, str(te)], check=True)
        subprocess.run(["git", "-C", str(te), "checkout", "-q", COMMIT], check=True)
    sys.path.insert(0, str(te))
    import numpy as np

    # TrackEval still uses the aliases removed in NumPy 1.24
    np.float, np.int, np.bool = float, int, bool  # type: ignore[attr-defined]
    import trackeval

    work = Path(a.work)
    shutil.rmtree(work, ignore_errors=True)
    gt_dir = work / "gt" / "MOT17-train"
    for s in a.seqs:
        (gt_dir / s / "gt").mkdir(parents=True)
        shutil.copy(Path(a.gt_root) / s / "gt" / "gt.txt", gt_dir / s / "gt" / "gt.txt")
        shutil.copy(Path(a.gt_root) / s / "seqinfo.ini", gt_dir / s / "seqinfo.ini")
    seqmap = work / "seqmap.txt"
    seqmap.write_text("name\n" + "\n".join(a.seqs) + "\n")
    trk_root = work / "trackers" / "MOT17-train"
    names = sorted(p.name for p in Path(a.tracks).iterdir() if p.is_dir())
    for n in names:
        (trk_root / n / "data").mkdir(parents=True)
        for s in a.seqs:
            shutil.copy(Path(a.tracks) / n / f"{s}.txt", trk_root / n / "data" / f"{s}.txt")

    ev_cfg = {
        **trackeval.Evaluator.get_default_eval_config(),
        "USE_PARALLEL": False,
        "PRINT_RESULTS": False,
        "PRINT_CONFIG": False,
        "OUTPUT_SUMMARY": False,
        "OUTPUT_DETAILED": False,
        "PLOT_CURVES": False,
        "TIME_PROGRESS": False,
    }
    ds_cfg = {
        **trackeval.datasets.MotChallenge2DBox.get_default_dataset_config(),
        "GT_FOLDER": str(work / "gt"),
        "TRACKERS_FOLDER": str(work / "trackers"),
        "BENCHMARK": "MOT17",
        "SPLIT_TO_EVAL": "train",
        "TRACKERS_TO_EVAL": names,
        "SEQMAP_FILE": str(seqmap),
        "SKIP_SPLIT_FOL": False,
        "PRINT_CONFIG": False,
    }
    metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
    res, _ = trackeval.Evaluator(ev_cfg).evaluate([trackeval.datasets.MotChallenge2DBox(ds_cfg)], metrics)
    out = {}
    for n in names:
        r = res["MotChallenge2DBox"][n]
        out[n] = {
            seq: {
                "HOTA": round(float(np.mean(v["pedestrian"]["HOTA"]["HOTA"])) * 100, 2),
                "IDF1": round(float(v["pedestrian"]["Identity"]["IDF1"]) * 100, 2),
                "MOTA": round(float(v["pedestrian"]["CLEAR"]["MOTA"]) * 100, 2),
                "IDSW": int(v["pedestrian"]["CLEAR"]["IDSW"]),
            }
            for seq, v in r.items()
        }
        c = out[n]["COMBINED_SEQ"]
        print(f"{n:28s} HOTA {c['HOTA']:5.2f}  IDF1 {c['IDF1']:5.2f}  MOTA {c['MOTA']:6.2f}  IDSW {c['IDSW']}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"trackeval_commit": COMMIT, "results": out}, indent=1))


if __name__ == "__main__":
    main()
