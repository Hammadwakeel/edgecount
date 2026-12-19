#!/usr/bin/env python3
"""Download MOT17 and extract the three static-camera training sequences used for counting.

MOT17 (https://motchallenge.net/data/MOT17/) is licensed CC BY-NC-SA 3.0. It is NOT committed;
this script downloads it locally. Only MOT17-02, MOT17-04 and MOT17-09 are used: they are the
static-camera sequences of the MOT17 training set (the others have a moving camera, where a
fixed counting line is meaningless). The FRCNN copy of each is used (all three copies share
the same images and ground truth).
"""

import argparse
import subprocess
import zipfile
from pathlib import Path

URL = "https://motchallenge.net/data/MOT17.zip"
SEQS = ["MOT17-02-FRCNN", "MOT17-04-FRCNN", "MOT17-09-FRCNN"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    a = ap.parse_args()
    data = Path(a.data)
    data.mkdir(parents=True, exist_ok=True)
    zp = data / "MOT17.zip"
    if not zp.exists() or not zipfile.is_zipfile(zp):
        subprocess.check_call(["curl", "-fL", "-C", "-", "-o", str(zp), URL])
    with zipfile.ZipFile(zp) as z:
        members = [m for m in z.namelist() if any(f"/train/{s}/" in m for s in SEQS)]
        z.extractall(data, members)
    for s in SEQS:
        d = data / "MOT17" / "train" / s
        n = len(list((d / "img1").glob("*.jpg")))
        print(s, n, "frames", "gt" if (d / "gt" / "gt.txt").exists() else "NO GT")


if __name__ == "__main__":
    main()
