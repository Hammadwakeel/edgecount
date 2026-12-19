# EdgeCount

Real-time people counting for retail and CCTV on an **NVIDIA Jetson Orin Nano**: YOLO11n person detection
(PyTorch, ONNX or TensorRT FP16/INT8), ByteTrack tracking, directional line-crossing counts, zone dwell
times and occupancy heatmaps, with a CSV/JSON event log, annotated video and a small web dashboard.
Everything runs on the device, so no video leaves the store.

![EdgeCount demo](media/demo.gif)

*Real Jetson Orin Nano output (TensorRT INT8). Full 30-60 s video: [media/demo.mp4](media/demo.mp4).*

<!-- RESULTS_AT_A_GLANCE -->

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
    D[Detector<br/>YOLO11n: .pt / .onnx /<br/>TensorRT FP16 / INT8]
    T[ByteTrack]
    L[LineCounter<br/>in / out per line]
    Z[ZoneMonitor + Heatmap<br/>occupancy, dwell]
    E[(events.csv<br/>events.jsonl)]
    V[annotated MP4<br/>H.264]
    ST[(state.json<br/>heatmap images)]
    API[FastAPI<br/>/api/state /api/hourly]
  end
  U[Dashboard<br/>browser]
  A & B & C --> S --> D --> T --> L & Z
  L & Z --> E
  L & Z --> V
  L & Z --> ST --> API --> U
  E --> API
```

One thread per camera, each with its own TensorRT execution context and tracker; all cameras share one event
log and one live-state file that the API serves.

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
  weights: models/yolo11n_int8.engine   # .pt | .onnx | .engine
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

<!-- RESULTS -->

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
scripts/jetson/bench_all.sh                      # FPS / latency / power, 1, 2, 4 streams (host script)
dr scripts/coco/eval_map.py                      # mAP per backend
dr scripts/mot/prepare_mot17.py                  # MOT17 02/04/09 (CC BY-NC-SA, not committed)
dr scripts/mot/count_eval.py --weights models/yolo11n_int8.engine --tag int8
python scripts/make_summary.py                   # -> results/summary.md
pytest -q                                        # unit tests (no GPU needed)
```

## Limitations

<!-- LIMITATIONS -->

## Licences

- Code: MIT, see [LICENSE](LICENSE).
- Ultralytics (YOLO11, trackers) is AGPL-3.0; EdgeCount imports it at runtime and does not vendor it. A closed-source
  commercial deployment needs an Ultralytics Enterprise licence or a different detector backend.
- MOT17: CC BY-NC-SA 3.0, not redistributed here; only the download script and our results are included.
  Milan et al., "MOT16: A Benchmark for Multi-Object Tracking", arXiv:1603.00831.
- COCO val2017: annotations CC BY 4.0, images under Flickr terms; not redistributed.
- Demo footage: Pexels License (Anvar Tushakov, Engin Akyurt), details in [media/SOURCES.md](media/SOURCES.md).
  The raw clips are not committed; `media/demo.*` are EdgeCount's annotated output.
