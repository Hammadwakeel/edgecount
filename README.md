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

**v2 (occlusion-robust pipeline, frozen tune/test protocol):**

- INT8 with MinMax calibration and the stem in FP16 now loses 0.7 AP points instead of 10.7.
- A person+head YOLO11n trained on CrowdHuman doubles person AP on crowds (0.260 -> 0.486).
- Head-mode counting reaches **93.1%** on HT21 crowds.
- Body mode with the new detector reaches 84.1% on all seven MOT17 sequences, and 90.0% on the three static ones (baseline 72.0%).
- These are different modes, and the accurate settings run below 15 FPS with overlay. See [v2 results](#occlusion-robust-counting-v2-person-head-detector-identity-fusion-stitching-int8-fixed).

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

### Occlusion-robust counting (v2): person+head detector, identity fusion, stitching, INT8 fixed

The protocol was frozen before any test run ([docs/EVAL_PROTOCOL.md](docs/EVAL_PROTOCOL.md)):

- **Tuning:** every setting was chosen on static MOT15 (PETS09-S2L1, TUD-Stadtmitte, TUD-Campus) and MOT20 (01/02/03/05). Choices are recorded in [configs/tune/SELECTED.md](configs/tune/SELECTED.md).
- **Testing, run once:**
  - all 7 MOT17 training sequences (02/04/09 static, 05/10/11/13 moving camera, 170 crossings);
  - HT21-01..04 (dense crowds, head ground truth, 840 crossings).
- **Lines:** one uniform rule per dataset.

Raw results are in `results/test/`. Tables come from [scripts/eval/count_table.py](scripts/eval/count_table.py).

**Detector.** YOLO11n person+head model, fine-tuned from COCO on CrowdHuman train01-03 (15,000 images), 25 epochs at 640 px on the Jetson. Scores on the 3,870 held-out CrowdHuman val images:

| Model | Person AP50-95 | Head AP50-95 |
|---|---|---|
| COCO YOLO11n (person class) | 0.260 | n/a |
| person+head, PyTorch | 0.486 | 0.394 |
| person+head, TensorRT FP16 | 0.486 | 0.394 |
| person+head, TensorRT INT8 (MinMax, blocks 0-2 FP16) | 0.479 | 0.390 |

**INT8 done properly** (COCO, 4,700 evaluation images):

- A per-block sensitivity scan on the 300 *calibration* images ([scripts/jetson/int8_sensitivity.sh](scripts/jetson/int8_sensitivity.sh)) showed the loss came from the entropy calibrator and the first three blocks (stem). No other block mattered.
- MinMax calibration alone gives person AP 0.511.
- MinMax with blocks 0-2 in FP16 gives **0.518** (all-class mAP 0.386), against 0.418 for entropy INT8 and 0.525 for FP16.
- Speed on the same board: FP16 24.1 FPS, INT8 MinMax 29.4 FPS, mixed INT8 26.4 FPS (headless, 1500 frames).

**Counting accuracy, test set, pooled** (one row per mode x tracker x stitching):

- `trk` = ByteTrack with track_buffer 90, match 0.9, low/new thresholds 0.05/0.3 and conf 0.05.
- `r200` = rearm 200 px.
- `stitch` = tight stitcher.
- `relink` = appearance relinker.

Bold rows were chosen on the tuning sets before the test.

| Detector, input | Mode / settings | MOT17 all 7 | MOT17 static 02/04/09 | MOT17 moving | HT21 | MOT17 HOTA / IDF1 |
|---|---|---|---|---|---|---|
| COCO FP16, 640 | body, default (old baseline) | 73.5% | 72.0% | 74.2% | 13.3% | 35.8 / 41.5 |
| COCO FP16, 1280 | body, default | 76.5% | 70.0% | 79.2% | 68.7% | 41.0 / 47.2 |
| COCO FP16, 1280 | **body trk r100 stitch** | 71.8% | 78.0% | 69.2% | 63.1% | 42.4 / 50.1 |
| person+head INT8, 960 | body, default | 78.8% | 68.0% | 83.3% | -5.0% | 45.4 / 55.1 |
| person+head INT8, 960 | **body trk r200 stitch** | 78.2% | 84.0% | 75.8% | 9.8% | 43.9 / 52.6 |
| person+head INT8, 1280 | body trk | **84.1%** | 84.0% | 84.2% | -126.9% | 46.5 / 56.7 |
| person+head INT8, 1280 | body trk r200 stitch | 76.5% | **90.0%** | 70.8% | -4.9% | 45.9 / 56.6 |
| person+head INT8, 960 | head, default | 39.4% | 54.0% | 33.3% | 60.8% | n/a |
| person+head INT8, 960 | head trk r200 stitch | 49.4% | 76.0% | 38.3% | 86.9% | n/a |
| person+head INT8, 1280 | **head trk r200 stitch** | 46.5% | 64.0% | 39.2% | **93.1%** | n/a |
| person+head INT8, 960 | fused, default | 74.1% | 60.0% | 80.0% | -31.7% | 45.8 / 56.4 |
| person+head INT8, 960 | **fused trk r200 relink** | 73.5% | 80.0% | 70.8% | -121.4% | 43.7 / 53.2 |
| person+head INT8, 960 | fused trk r200 relink stitch | 76.5% | 88.0% | 71.7% | -130.8% | 43.3 / 52.9 |
| person+head INT8, 1280 | fused, default | 73.5% | 54.0% | 81.7% | -17.7% | **47.3 / 57.8** |

Accuracy can go below zero: over-counting by more than the true total gives a negative score.

Per-sequence tables for every row and size (640/960/1280) are in `results/test/*.json`.

What the test shows:

- **Above 80% on both, but with different modes.** Head mode (chosen on the tuning sets) reaches **93.1%** on HT21 crowds (86.9% at 960). Body mode with the person+head detector reaches 84.1% on all of MOT17 (1280, tuned tracker, a row not chosen on the tuning sets) and 90.0% on the three static MOT17 sequences with rearm + stitching. The baseline was 72.0% on those same 50 crossings.
  - No single configuration is above 80% on both datasets.
  - Matching the counting anchor to the scene (heads for dense crowds, feet for street-level views) is a deployment choice made after seeing these results. It is not a tuned result.
- **Rearm + stitching help on static cameras and hurt on moving cameras.** On static cameras they reduce double counts (static 02/04/09: 76.0% -> 90.0% at 1280). On moving cameras, people really do cross the image line back and forth as the camera pans, and the ground-truth counter counts every crossing.
- **The fused body+head identity did not pay off for counting.** In dense HT21 scenes it merges and switches identities, which causes heavy over-counting. On MOT17 it gives the best tracking scores (HOTA 47.3, IDF1 57.8 at 1280, against 41.0 / 47.2 for the COCO body baseline) but not the best counts.
- **Body counting at the head point over-counts badly in HT21.** Body boxes in dense crowds jitter across a horizontal line. Head boxes are stable.

**Speed with overlay + H.264** (1080p clip, 900 frames, worker7, 15 W, [results/raw/bench_overlay/](results/raw/bench_overlay)):

| Detector, input, precision | Counting | FPS | e2e p50 / p95 (ms) | Track ms (p50) | Draw ms (p50) | Board W |
|---|---|---|---|---|---|---|
| COCO, 640, INT8 mixed | body | 19.5 | 30.7 / 39.1 | n/r | n/r | 6.10 |
| COCO, 960, INT8 mixed | body | 15.2 | 43.0 / 48.8 | n/r | n/r | 6.20 |
| COCO, 1280, INT8 mixed | body | 10.0 | 75.7 / 82.2 | n/r | n/r | 6.08 |
| person+head, 640, INT8 mixed | body + stitch | 14.7 | 41.2 / 50.2 | 16.5 | 19.3 | n/r |
| person+head, 960, INT8 mixed | body + stitch | 11.8 | 55.1 / 63.1 | 21.7 | 21.9 | n/r |
| person+head, 1280, INT8 mixed | body + stitch | 8.7 | 83.9 / 89.3 | 24.1 | 23.7 | n/r |
| person+head, 640 / 960 / 1280 | fused + relink | 12.6 / 9.9 / 7.1 | 51.1 / 68.9 / 104.8 (p50) | 26.5 / 35.6 / 42.4 | ~20-27 | n/r |

n/r = not reported in this table: per-frame timings and tegrastats logs are in `results/raw/`.

- Only the COCO model at 640 and 960 keeps the 15 FPS overlay target.
- The person+head model is slower because it tracks about twice as many boxes (heads + bodies, low thresholds) in Python.
- Accurate profiles (1280, head or fused) run at 7-9 FPS with overlay.
- Profiles:
  - **fast**: COCO 640, INT8 mixed, 19.5 FPS.
  - **balanced**: COCO 960, INT8 mixed, 15.2 FPS.
  - **crowd**: person+head 960, head mode, 11.8 FPS or less.
  - **accurate**: 1280, 7-9 FPS.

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
- INT8 cost is fixed in v2 (MinMax + FP16 stem, -0.7 AP). QAT was not tried.
- v2: no single counting configuration is above 80% on both MOT17 and HT21. Head mode wins in dense crowds,
  body mode on street-level views, and choosing between them per camera is a manual deployment decision.
- v2: the fused body+head identity and the HSV appearance relinker improved tracking scores (IDF1) but not
  counting. A learned ReID model (e.g. OSNet) was not tried, and nor was an OC-SORT-style tracker.
- v2: the rearm rule hurts on moving cameras, where the image line moves with the camera.
- v2: the tuned tracker settings from MOT20 did not transfer to every test sequence (see the test table).
- The person+head model tracks heads and bodies in Python, so it misses the 15 FPS overlay target at 640 (14.7 FPS).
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
