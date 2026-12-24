# Media and data sources

The raw input clips and datasets are **not** committed. `media/demo.mp4` and `media/demo.gif` are
EdgeCount's annotated output (modified works), produced on a Jetson Orin Nano.

## Demo / benchmark footage (Pexels License)

| File (downloaded to `media_in/`) | Source | Creator | Used for |
|---|---|---|---|
| `pexels_4750076_mall_corridor.mp4` (1920x1080, 25 fps, 11.9 s) | https://www.pexels.com/video/people-walking-inside-a-shopping-mall-4750076/ | Anvar Tushakov | demo part 1 (corridor line + lanes), GIF |
| `pexels_20597684_mall_atrium.mp4` (1920x1080, 29.97 fps, 59.9 s) | https://www.pexels.com/video/people-walking-around-a-shopping-mall-20597684/ | Engin Akyurt | demo part 2 (atrium), all FPS/latency/power benchmarks |
| `pexels_6641527_store_entrance.mp4` (4K original, re-encoded to 1920x1080 H.264, 30 fps, ~20 s) | https://www.pexels.com/video/people-going-inside-a-store-with-automatic-sliding-doors-6641527/ | Casey Whalen | v3: "entrance" camera (door entry/exit line, returning-visitor demo), camera simulator |

v3 `media/demo.mp4` / `demo.gif`: the three clips above played in real time as three looping
cameras (`configs/live/demo_3cams.yaml`) through `edgecount live --record` on one Orin Nano.

Licence: [Pexels License](https://www.pexels.com/license/): free to use, modification allowed,
attribution not required (given here anyway); do not sell unaltered copies, do not redistribute on
stock platforms, do not show identifiable people in a bad light. The demo shows the clips with
detection boxes, counting lines and statistics only. Download: `scripts/download_demo_media.sh`.

## Software used by the v3 live deployment

| Component | Licence | Use |
|---|---|---|
| mediamtx 1.9.3 (https://github.com/bluenviron/mediamtx), image `bluenviron/mediamtx:1.9.3-ffmpeg` | MIT | RTSP camera simulator (`deploy/cameras/`), not bundled |
| OSNet architecture (Zhou et al., ICCV 2019), re-implemented in `edgecount/osnet.py` after torchreid (https://github.com/KaiyangZhou/deep-person-reid) | MIT (torchreid code) | ReID embedder |
| OSNet x0.25 / x1.0 MSMT17-trained weights from the torchreid model zoo | weights trained on MSMT17 (research-use dataset) | downloaded by `scripts/reid/export_osnet.py`, never committed |

## Datasets (downloaded by scripts, never committed)

| Dataset | Licence | Used for | Script |
|---|---|---|---|
| MOT17 training sequences 02, 04, 09 (https://motchallenge.net/data/MOT17/) | CC BY-NC-SA 3.0 | counting accuracy against ground-truth tracks | `scripts/mot/prepare_mot17.py` |
| COCO val2017 images + annotations (https://cocodataset.org) | annotations CC BY 4.0, images per Flickr terms | INT8 calibration (300 images) and mAP (other 4700 images) | `scripts/coco/prepare_coco.py` |
| Market-1501 (Zheng et al., ICCV 2015) | research use only; not redistributed | ReID rank-1/mAP and threshold calibration (numbers only) | `scripts/reid/eval_market.py` |
| EPFL multi-camera pedestrians, Laboratory 6p (Fleuret et al., TPAMI 2008, https://www.epfl.ch/labs/cvlab/data/data-pom-index-php/) | research use; not redistributed | cross-camera / re-entry ReID test (numbers only) | `scripts/reid/eval_epfl.py` |
| CrowdHuman, MOT15/MOT20, HT21 (see README v2 sections) | non-commercial research | detector fine-tune, tuning and frozen test | `scripts/` |
| YOLO11n weights (https://github.com/ultralytics/assets) | AGPL-3.0 (Ultralytics) | detector | downloaded by `scripts/jetson/export_engines.py` |

MOT17 citation: A. Milan, L. Leal-Taixe, I. Reid, S. Roth, K. Schindler, "MOT16: A Benchmark for
Multi-Object Tracking", arXiv:1603.00831, 2016.
