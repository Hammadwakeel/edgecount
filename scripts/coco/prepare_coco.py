#!/usr/bin/env python3
"""Prepare COCO val2017 for INT8 calibration and evaluation (run inside the EdgeCount container).

Downloads (if missing) into DATA_DIR (default data/):
  val2017.zip         COCO val2017 images (official: http://images.cocodataset.org/zips/val2017.zip,
                      815,585,330 bytes, MD5 442b8da7639aecaf257c1dceb8ba8c80). A Hugging Face mirror is tried
                      first because the official host was throttled to ~25 KB/s when this was written;
                      the file is accepted only if its MD5 matches the official one.
  coco2017labels.zip  Ultralytics YOLO-format labels for COCO 2017

Splits val2017 (5000 images) into two DISJOINT sets with a fixed seed:
  calib.txt  300 images, used only for TensorRT INT8 calibration
  eval.txt   the remaining 4700 images, used for every mAP number in results/
COCO images: annotations CC BY 4.0, images under their Flickr licences (https://cocodataset.org/#termsofuse).
Nothing from COCO is committed to the repository.
"""
import argparse
import hashlib
import random
import shutil
import subprocess
import zipfile
from pathlib import Path

VAL_URLS = ["http://images.cocodataset.org/zips/val2017.zip",
            "https://huggingface.co/datasets/nyanko7/coco-hosted/resolve/main/val2017.zip"]
VAL_MD5 = "442b8da7639aecaf257c1dceb8ba8c80"
LABELS_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip"


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(urls, dest: Path) -> None:
    if dest.exists():
        return
    for url in urls:
        print("downloading", url)
        if subprocess.call(["curl", "-fL", "-C", "-", "-o", str(dest), url]) == 0:
            return
    raise SystemExit(f"download failed: {dest.name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--n-calib", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    data = Path(a.data).resolve()
    data.mkdir(parents=True, exist_ok=True)
    vz, lz = data / "val2017.zip", data / "coco2017labels.zip"
    fetch(VAL_URLS[::-1], vz)
    fetch([LABELS_URL], lz)
    got = md5(vz)
    print("val2017.zip md5", got, "OK" if got == VAL_MD5 else "MISMATCH")
    if got != VAL_MD5:
        raise SystemExit("val2017.zip checksum mismatch")

    coco = data / "coco"
    img_dir = coco / "images" / "val2017"
    if not (coco / "labels" / "val2017").is_dir():
        with zipfile.ZipFile(lz) as z:  # extracts coco/labels/..., coco/val2017.txt, ...
            z.extractall(data)
    if not img_dir.is_dir() or len(list(img_dir.glob("*.jpg"))) < 5000:
        img_dir.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(vz) as z:
            z.extractall(coco / "images")
    images = sorted(img_dir.glob("*.jpg"))
    assert len(images) == 5000, len(images)

    rnd = random.Random(a.seed)
    calib = sorted(rnd.sample(images, a.n_calib))
    cset = set(calib)
    evals = [p for p in images if p not in cset]
    (coco / "calib.txt").write_text("".join(f"./images/val2017/{p.name}\n" for p in calib))
    (coco / "eval.txt").write_text("".join(f"./images/val2017/{p.name}\n" for p in evals))

    import yaml
    from ultralytics.utils import ROOT

    names = yaml.safe_load((ROOT / "cfg" / "datasets" / "coco.yaml").read_text())["names"]
    for split in ("calib", "eval"):
        cfg = {"path": str(coco), "train": f"{split}.txt", "val": f"{split}.txt", "names": names}
        (coco / f"{split}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"calib {len(calib)} images, eval {len(evals)} images (disjoint), yaml in {coco}")
    shutil.disk_usage(data)


if __name__ == "__main__":
    main()
