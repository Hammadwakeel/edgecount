# Media and data sources

The raw input clips and datasets are **not** committed. `media/demo.mp4` and `media/demo.gif` are
EdgeCount's annotated output (modified works), produced on a Jetson Orin Nano.

## Demo / benchmark footage (Pexels License)

| File (downloaded to `media_in/`) | Source | Creator | Used for |
|---|---|---|---|
| `pexels_4750076_mall_corridor.mp4` (1920x1080, 25 fps, 11.9 s) | https://www.pexels.com/video/people-walking-inside-a-shopping-mall-4750076/ | Anvar Tushakov | demo part 1 (corridor line + lanes), GIF |
| `pexels_20597684_mall_atrium.mp4` (1920x1080, 29.97 fps, 59.9 s) | https://www.pexels.com/video/people-walking-around-a-shopping-mall-20597684/ | Engin Akyurt | demo part 2 (atrium), all FPS/latency/power benchmarks |

Licence: [Pexels License](https://www.pexels.com/license/): free to use, modification allowed,
attribution not required (given here anyway); do not sell unaltered copies, do not redistribute on
stock platforms, do not show identifiable people in a bad light. The demo shows the clips with
detection boxes, counting lines and statistics only. Download: `scripts/download_demo_media.sh`.

## Datasets (downloaded by scripts, never committed)

| Dataset | Licence | Used for | Script |
|---|---|---|---|
| MOT17 training sequences 02, 04, 09 (https://motchallenge.net/data/MOT17/) | CC BY-NC-SA 3.0 | counting accuracy against ground-truth tracks | `scripts/mot/prepare_mot17.py` |
| COCO val2017 images + annotations (https://cocodataset.org) | annotations CC BY 4.0, images per Flickr terms | INT8 calibration (300 images) and mAP (other 4700 images) | `scripts/coco/prepare_coco.py` |
| YOLO11n weights (https://github.com/ultralytics/assets) | AGPL-3.0 (Ultralytics) | detector | downloaded by `scripts/jetson/export_engines.py` |

MOT17 citation: A. Milan, L. Leal-Taixe, I. Reid, S. Roth, K. Schindler, "MOT16: A Benchmark for
Multi-Object Tracking", arXiv:1603.00831, 2016.
