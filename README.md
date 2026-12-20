# EdgeCount

Real-time people counting for retail and CCTV on an **NVIDIA Jetson Orin Nano**: YOLO11n person detection
(PyTorch, ONNX or TensorRT FP16/INT8), ByteTrack tracking, directional line-crossing counts, zone dwell
times and occupancy heatmaps, with a CSV/JSON event log, annotated video and a small web dashboard.
Everything runs on the device, so no video leaves the store.

![EdgeCount demo](media/demo.gif)

*Real Jetson Orin Nano output (TensorRT FP16, 15 W mode). Full 48 s video (H.264, 1280x720): [media/demo.mp4](media/demo.mp4).*

**Measured on a Jetson Orin Nano 8 GB (L4T R36.3, `nvpmodel` 15W, the highest mode on this image):**
24.6 FPS for one 1080p stream with TensorRT FP16 (e2e latency p50 33.5 ms, 5.6 W board power), 47.5 FPS
aggregate over 2 streams with INT8. FP16 keeps the PyTorch accuracy (person AP50-95 0.525 on COCO);
the INT8 engine is faster but loses 10.7 AP points. Counting accuracy on MOT17 is **72%**, below the
90% target of a typical client brief; see [Results](#results) and [Limitations](#limitations).

## Who needs it

Store owners, mall operators and integrators who already have IP cameras and want footfall numbers without
sending video to the cloud:

- **Entrance camera:** people in / out per hour, with the direction taken from a line you draw.
- **Aisle camera:** heatmap of where people spend time, plus visits and average dwell per zone (shelf, promo stand).
- **Checkout camera:** queue occupancy and waiting time per zone.

One Jetson Orin Nano handles several 1080p streams (measured below), so a small store needs one box.

## Architecture

```mermaid
flowchart LR
  subgraph Cameras
    A[RTSP camera<br/>entrance]
    B[RTSP camera<br/>aisle]
    C[video file /<br/>image folder]
  end
  subgraph Jetson["Jetson Orin Nano (Docker, JetPack 6)"]
    S[VideoSource<br/>GStreamer nvv4l2decoder<br/>or FFmpeg]
    D[Detector<br/>YOLO11n COCO or person+head<br/>TensorRT FP16 / INT8]
    T[ByteTrack<br/>bodies and/or heads]
    F[Identity<br/>body / head / fused<br/>+ appearance relink]
    SS[Tracklet stitcher<br/>delay buffer, Hungarian]
    L[LineCounter<br/>hysteresis, rearm,<br/>cooldown]
    Z[ZoneMonitor + Heatmap<br/>occupancy, dwell]
    E[(events.csv<br/>events.jsonl)]
    V[annotated MP4<br/>H.264]
    ST[(state.json<br/>heatmap images)]
    API[FastAPI<br/>/api/state /api/hourly]
  end
  U[Dashboard<br/>browser]
  A & B & C --> S --> D --> T --> F --> SS --> L
  F --> Z
  L & Z --> E
  L & Z --> V
  L & Z --> ST --> API --> U
  E --> API
```

One thread per camera, each with its own TensorRT execution context and tracker; all cameras share one event
log and one live-state file that the API serves.

The counting chain after the detector is one module, [edgecount/engine.py](edgecount/engine.py). Both the
live pipeline and the offline tuner ([scripts/tune/replay.py](scripts/tune/replay.py)) use it, so tuned and deployed
behaviour are identical. Each stage is its own class, configured under `counting:` / `lines:`:

- **Identity** ([fusion.py](edgecount/fusion.py), [heads.py](edgecount/heads.py)):
  - `body` counts person tracks.
  - `head` tracks heads from the person+head detector and uses the associated body (or a virtual foot) as the point.
  - `fused` runs two trackers and binds a head track and a body track into one identity after a few consistent frames (head centre in the upper 40% of the body). An occluded body then keeps its head track and vice versa.
  - An optional relinker hands a lost identity to a new track that starts nearby and looks the same (HSV torso histogram).
- **Tracklet stitcher** ([stitcher.py](edgecount/stitcher.py)): holds tracks for `delay_frames` and re-links
  tracklets broken by occlusion.
  - Matching is a Hungarian assignment over motion extrapolation, appearance and gap cost.
  - It only links tracks the tracker can no longer revive and skips ambiguous links.
  - It revokes a link if the old track comes back.
- **Line counter** ([counter.py](edgecount/counter.py)): segment crossing with a hysteresis band, plus three options:
  - `rearm_px`: a track counts again only after walking that far from the line.
  - `cooldown_frames`.
  - `count_once`.

## Quick start (Jetson, JetPack 6)

```bash
git clone <this repo> edgecount && cd edgecount
scripts/download_demo_media.sh                      # two Pexels clips into media_in/ (not committed)
docker compose build                                # FROM ultralytics/ultralytics:8.3.49-jetson-jetpack6 (L4T R36.3)
# build the TensorRT engines on the device once (engines are GPU/TensorRT specific)
docker compose run --rm --entrypoint python3 edgecount scripts/jetson/export_engines.py --only fp16
docker compose up                                   # counts the demo clip, dashboard on http://<jetson>:8080
```

Without compose (one-liner):

```bash
docker run --rm -it --runtime nvidia --ipc host -v $PWD:/app -w /app edgecount:jetson \
  run --config configs/demo_corridor.yaml --weights models/yolo11n_fp16.engine
```

On a PC with a CUDA GPU (or CPU) the same package works with `pip install -e ".[vision,api]"` and `.pt` weights.

## Configuration

One YAML file lists the model, tracker, outputs and cameras. Coordinates can be pixels or fractions of the frame
(`coords: normalized`), so the same config works at any resolution.

```yaml
model:
  weights: models/yolo11n_fp16.engine   # .pt | .onnx | .engine
  imgsz: 640
  conf: 0.1                              # low on purpose: ByteTrack also uses low-score boxes
  classes: [0]                           # COCO person
tracker: {type: bytetrack}               # or botsort
output: {dir: runs/store, save_video: false, state_every_s: 1.0}
sources:
  - name: entrance
    uri: rtsp://CAMERA_HOST:554/stream1  # file, image folder, RTSP URL or camera index
    coords: normalized
    lines:
      - name: door
        p1: [0.15, 0.62]                 # stand on p1, look at p2: left -> right = IN
        p2: [0.85, 0.62]
        hysteresis_px: 6                 # suppresses double counts from box jitter
  - name: aisle
    uri: rtsp://CAMERA_HOST:554/stream2
    coords: normalized
    zones:
      - name: promo_shelf
        polygon: [[0.05, 0.40], [0.45, 0.40], [0.45, 0.95], [0.05, 0.95]]
```

Full example: [configs/store_3cams.yaml](configs/store_3cams.yaml). Commands:

| Command | What it does |
|---|---|
| `edgecount run --config cfg.yaml [--weights X] [--max-frames N] [--no-video]` | process all sources concurrently |
| `edgecount serve --dir runs/store --port 8080` | REST API + dashboard over a live or finished run |
| `edgecount check --config cfg.yaml` | print OpenCV/GStreamer/TensorRT/torch versions and validate the config |

**Outputs** in `output.dir`: `events.csv` / `events.jsonl` (ISO-8601 timestamps; `cross` events with
line, track id, direction and running totals; `zone_enter` / `zone_exit` with dwell seconds), `summary.json`
(counts, FPS, latency percentiles), `timings_<source>.csv` (per-frame stage timings), `<source>_annotated.mp4`,
`state.json` and `heatmap_<source>.jpg` for the dashboard.

**Counting rule.** A track's anchor point (bottom-centre of the box by default, i.e. the feet) must change side of
the line *and* its movement segment must intersect the drawn line segment, so people walking around the end of the
line are not counted. A person who walks in and back out is counted once in each direction.

**RTSP.** On a Jetson the source first tries a GStreamer pipeline with the hardware decoder
(`rtspsrc ! rtph264depay ! h264parse ! nvv4l2decoder ! nvvidconv ! appsink`) and falls back to OpenCV/FFmpeg;
live sources reconnect with exponential back-off.

## Results

All numbers come from [results/summary.md](results/summary.md) (generated from `results/raw/`). Hardware:
Jetson Orin Nano 8 GB (`Engineering Reference Developer Kit Super` per device tree), L4T R36.3, `nvpmodel`
mode 0 = 15W, the higher of the two modes on this image (15W, 7W), left unchanged; Docker image built from
`ultralytics/ultralytics:8.3.49-jetson-jetpack6` (TensorRT 8.6.2, torch 2.3.0). Idle board power: 3.08 W.

### Throughput, latency, power (YOLO11n, 640 px, 1920x1080 clip, headless)

Pipeline: decode (OpenCV/FFmpeg on CPU) -> detect -> ByteTrack -> line counter, no drawing. 1500 frames per stream
after warm-up. `e2e` = predict (letterbox + inference + NMS) + tracking + counting. Power = mean `VDD_IN`
(whole board) from `tegrastats` at 200 ms during the processing window.

| Backend | Streams | FPS / stream | Aggregate FPS | e2e p50 (ms) | e2e p95 (ms) | Inference p50 (ms) | Board power (W) | mJ / frame |
|---|---|---|---|---|---|---|---|---|
| PyTorch FP32 | 1 | 21.3 | 21.3 | 40.2 | 41.2 | 24.0 | 6.40 | 300 |
| ONNX Runtime (CUDA EP) | 1 | 19.3 | 19.3 | 47.6 | 49.2 | 30.1 | 7.29 | 378 |
| **TensorRT FP16** (default) | 1 | **24.6** | 24.6 | **33.5** | 35.0 | 12.3 | 5.58 | 227 |
| TensorRT INT8 | 1 | 29.2 | 29.2 | 27.7 | 29.2 | 9.7 | 5.52 | 189 |
| TensorRT INT8 | 2 | 23.8 | 47.5 | 33.4 | 37.8 | 10.0 | 6.24 | 131 |
| TensorRT INT8 | 4 | 12.1 | 48.3 | 71.0 | 93.7 | 12.1 | 6.35 | 131 |

With drawing + heatmap + H.264 encoding (the demo video), FP16 runs at 15.2 FPS on one 1080p stream.
GPU inference is only ~10-12 ms of each frame; the rest is CPU work in Python (letterbox, NMS, tracking, decode),
which is why throughput saturates at ~48 FPS beyond two streams.

### Detection accuracy cost of INT8 (COCO val2017)

4700 val2017 images not used for calibration (the other 300 calibrated INT8), Ultralytics validator, 640 px.

| Model | Person AP50-95 | Person AP50 | All-class mAP50-95 |
|---|---|---|---|
| PyTorch FP32 | 0.5249 | 0.7533 | 0.3934 |
| TensorRT FP16 | 0.5249 | 0.7533 | 0.3936 |
| TensorRT INT8 (entropy calibration, 300 images) | 0.4175 | 0.6470 | 0.2591 |
| TensorRT INT8, Detect head kept in FP16 | 0.4167 | 0.6464 | 0.2590 |

INT8 minus FP16: **-10.7 points person AP50-95**. Both engines are static 1x3x640x640 builds from the same ONNX
([scripts/jetson/build_trt.py](scripts/jetson/build_trt.py)). Keeping the head in FP16 did not help, so the loss
comes from the quantised backbone/neck; FP16 is the default engine.

### Counting accuracy (MOT17 ground truth)

Static-camera MOT17 training sequences 02, 04, 09, one counting line each, fixed before any detector run
([configs/mot17/lines.yaml](configs/mot17/lines.yaml)). True in/out counts come from the GT tracks through the same
counter. Accuracy = 1 - |pred - true| / true, overall = 1 - sum|errors| / sum(true) over sequences and directions.

| Engine | MOT17-02 (true 5 in / 16 out) | MOT17-04 (9 / 9) | MOT17-09 (1 / 10) | Overall (50 crossings) |
|---|---|---|---|---|
| TensorRT FP16 | 1 / 9 | 9 / 10 | 3 / 10 | **72.0%** |
| PyTorch FP32 | 1 / 9 | 11 / 9 | 3 / 10 | 70.0% |
| TensorRT INT8 | 1 / 9 | 3 / 6 | 2 / 8 | 54.0% |
| PyTorch FP32 at 1280 px (ablation, same sequences) | 3 / 10 | 9 / 9 | 3 / 9 | 78.0% |

10 of the 21 GT crossings in MOT17-02 happen while the person is fully occluded (MOT visibility <= 0.05).
Counting only GT crossings with >= 25% visibility (a secondary metric defined after seeing the results,
36 crossings) gives FP16 72.2%, INT8 69.4%, 1280 px 75.0%.

## Dashboard

![dashboard](docs/dashboard.png)

`edgecount serve` serves a single HTML page (no external assets) that polls `/api/state`, `/api/hourly` and
`/api/events` every 2 s: live in/out counters per line, zone occupancy and dwell, hourly bar chart and the latest
heatmap per camera.

## Reproduce

All numbers above come from [results/summary.md](results/summary.md), generated by `python scripts/make_summary.py`
from the raw logs in `results/raw/`.

```bash
# on the Jetson, inside the repo
docker build -t edgecount:jetson .
dr() { docker run --rm --runtime nvidia --ipc host -v $PWD:/app -w /app --entrypoint python3 edgecount:jetson "$@"; }
dr scripts/coco/prepare_coco.py                  # COCO val2017: 300 calibration / 4700 evaluation images
dr scripts/jetson/export_engines.py              # ONNX, TensorRT FP16, TensorRT INT8 (calibrated)
scripts/jetson/run_all.sh                        # benchmarks + power, demos, COCO mAP, MOT17 counting (host)
scripts/jetson/run_int8_fp16head.sh              # INT8 with FP16 head + 1280 px counting ablation
dr scripts/coco/eval_map.py                      # mAP per backend
dr scripts/mot/prepare_mot17.py                  # MOT17 02/04/09 (CC BY-NC-SA, not committed)
dr scripts/mot/count_eval.py --weights models/yolo11n_int8.engine --tag int8
python scripts/make_summary.py                   # -> results/summary.md
pytest -q                                        # unit tests (no GPU needed)
```

## Limitations

- **Counting accuracy is 72% on MOT17 (FP16), not the >= 90% many briefs ask for.** Misses come from crowded,
  occluded scenes and small distant people at 640 px (1280 px input improves it to 78% at a large FPS cost), plus
  track fragmentation, because a track born past the line is never counted. The evaluation has only 50 crossings, so
  each error moves the score by 2 points. Site-specific line placement (a top-down camera at the door) is the usual
  way to reach 90%+, and it is not measured here.
- Jitter double counts still happen with a 4 px hysteresis (visible in the demo event log: one track
  out/in/out within 2 s). Larger hysteresis or a minimum-distance rule per track would reduce them.
- INT8 costs 10.7 person-AP points with plain entropy calibration; percentile/MinMax calibration or QAT is untested.
- The `ultralytics:latest-jetson-jetpack6` image does not run on L4T R36.3 (`device kernel image is invalid`),
  so the image is pinned to 8.3.49 (last R36.3 build). Its OpenCV has no GStreamer, so RTSP uses FFmpeg
  (CPU decode); the hardware-decode GStreamer path is implemented but was not exercised. No live camera
  was tested; RTSP reconnect logic is unit-untested.
- Throughput is CPU-bound beyond two 1080p streams (about 48 FPS aggregate).
- Power is whole-board `VDD_IN` and includes the idle research services running on the device (idle 3.08 W).

## Licences

- Code: MIT, see [LICENSE](LICENSE).
- Ultralytics (YOLO11, trackers) is AGPL-3.0; EdgeCount imports it at runtime and does not vendor it. A closed-source
  commercial deployment needs an Ultralytics Enterprise licence or a different detector backend.
- MOT17: CC BY-NC-SA 3.0, not redistributed here; only the download script and our results are included.
  Milan et al., "MOT16: A Benchmark for Multi-Object Tracking", arXiv:1603.00831.
- COCO val2017: annotations CC BY 4.0, images under Flickr terms; not redistributed.
- CrowdHuman (training data of the person+head model): non-commercial research use only
  (https://www.crowdhuman.org). **The trained person+head weights are research-only** and are not committed or
  distributed; `scripts/train/` reproduces them.
- MOT15, MOT20 (tuning) and HT21 / CroHD (testing): CC BY-NC-SA 3.0, research use, https://motchallenge.net;
  not redistributed.
- TrackEval (HOTA / IDF1): MIT, cloned at a pinned commit by `scripts/eval/run_trackeval.py`.
- Demo footage: Pexels License (Anvar Tushakov, Engin Akyurt), details in [media/SOURCES.md](media/SOURCES.md).
  The raw clips are not committed; `media/demo.*` are EdgeCount's annotated output.
