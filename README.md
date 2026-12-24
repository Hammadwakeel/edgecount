# EdgeCount

People counting and returning-visitor recognition for retail and CCTV, running entirely on an
**NVIDIA Jetson Orin Nano 8 GB**. Several RTSP cameras share one box. For each camera you get directional
entry/exit counts per door line, and a per-camera mode (body or head) picked automatically from crowd density.
Cross-camera re-identification stores embeddings only. A health/metrics API, a live dashboard and a
one-command docker compose deploy are included. No video leaves the site.

![EdgeCount v3 demo](media/demo.gif)

*Real output of one Jetson Orin Nano (15 W): three cameras in one batched TensorRT inference, entry/exit per
line, and "returning" tags (magenta) when a visitor's embedding matches one seen earlier. Full 60 s video
(H.264, 1280x720): [media/demo.mp4](media/demo.mp4). Clips: Pexels, see [media/SOURCES.md](media/SOURCES.md).*

**v3 headline numbers** (Orin Nano 8 GB, L4T R36.3, `nvpmodel` 15W; the commands are given with each table):

| What | Result |
|---|---|
| 3 streams on one Orin Nano, person+head model (INT8, batch 3, 960 px), headless | **20.8 / 21.1 / 21.1 FPS per stream**, latency p50 60-81 ms, 10.9 W board, CPU 31% |
| Same, with the 3-camera mosaic recorded to H.264 | 18.9 / 19.2 / 19.2 FPS per stream, 11.1 W, CPU 42% |
| Same at 640 px | 22.7 / 23.0 / 23.0 FPS per stream, 7.7 W |
| v2 pipeline on the same 3 clips (thread per camera) | 7.6 / 6.4 / 6.4 FPS per stream |
| Tracker (vectorised ByteTrack, output identical to Ultralytics) | 4.8x faster on HT21-03 (51.7 -> 10.7 ms p50 per frame, 497 boxes per frame) |
| Live RTSP, 3 cameras with ReID, 1 h soak with outages injected | 3700 s, 3 outages: all cameras came back on their own, 13-18 s after the outage ended (atrium once 84 s); RSS flat at 1345-1357 MB for the last 40 min; 15.0 / 11.0 / 12.1 FPS (caps 15 / 12.5 / 15) |
| Auto body/head mode, frozen test, run once | 1280 px: **MOT17 76.5%, HT21 92.9%**; 960 px (primary): MOT17 78.2%, HT21 38.2% |
| ReID, OSNet-x1.0 TensorRT FP16, Market-1501 (cross-domain, trained on MSMT17) | rank-1 53.1%, mAP 27.9%, 1.1 ms per crop |
| ReID, EPFL Laboratory 6p, cross-camera (4 cameras) | rank-1 80.4%, mAP 73.2% (56 queries) |

Some of these targets were missed, and it is stated where:

- The auto rule at the primary 960 px keeps two dense HT21 sequences in body mode. Their densities (53-54 heads/MPx) sit just under the threshold of 55.19, which was tuned on MOT15/MOT20 only. So "above 80% on both datasets" is still not met by one frozen configuration.
- The ReID match threshold taken from Market-1501 does not transfer to the EPFL cameras: 58.6% false matches between different people at that threshold.

Details are in [v3 results](#v3-results).

Earlier versions (kept below as history):

- **v1:** single-stream pipeline, 24.6 FPS FP16, 72% on MOT17.
- **v2:** occlusion-robust person+head model. Fixed INT8 (-0.7 AP instead of -10.7). Head mode reaches 93.1% on HT21 and body mode 84.1% on MOT17, but with different settings.

## Who needs it

- **Retail shop with a few IP cameras.** Entry/exit per door, people in store now, and the share of returning visitors, without sending video to a cloud service. One Orin Nano handles three 1080p cameras (measured below).
- **Venue or office reception.** Guest in/out counts per door line, plus returning-person recognition across cameras. Only anonymous embeddings are stored, never images.
- **Warehouse or site with several RTSP cameras.** Live counts and occupancy per camera and ROI on a Jetson, with health checks, reconnects and Prometheus metrics for the integrator's monitoring.

## v3: live multi-camera service

```mermaid
flowchart LR
  subgraph Cams[IP cameras / NVR]
    C1[RTSP entrance]
    C2[RTSP corridor]
    C3[RTSP atrium]
  end
  subgraph Jetson["Jetson Orin Nano: one container (docker compose)"]
    G1[gst-launch: rtspsrc, h264parse,<br/>nvv4l2decoder NVDEC, nvvidconv VIC<br/>drop-frame-interval to 15 fps]
    I[infer thread<br/>polls all cameras, no waiting<br/>one batch-3 TensorRT call<br/>GPU letterbox + batched NMS]
    M[counting loop<br/>vectorised ByteTrack<br/>auto body/head mode<br/>line counter, in/out]
    R[ReID worker async<br/>OSNet TensorRT FP16<br/>gallery, TTL decay<br/>embeddings only]
    V[render thread<br/>overlay off the hot path<br/>x264 recording, snapshots]
    API[FastAPI :8080<br/>/api/health /api/state<br/>/api/events /metrics]
  end
  D[Dashboard<br/>browser]
  C1 & C2 & C3 --> G1 --> I --> M --> R
  M --> V
  M & R --> API --> D
  V --> API
```

Where the speed comes from (v2 measured 16-42 ms of Python tracking plus about 20 ms of drawing per frame):

- **Hardware decode.** Each camera is a `gst-launch-1.0` subprocess: `rtspsrc protocols=tcp` -> `h264parse config-interval=-1` -> `nvv4l2decoder` (NVDEC) -> `nvvidconv` (VIC resize to 1280x720 BGRx) -> raw frames on a pipe.
  - The container's OpenCV has no GStreamer, so frames are not decoded by OpenCV.
  - The 15 fps cap per camera is applied inside the decoder (`drop-frame-interval`), so dropped frames are never copied.
  - The Orin Nano has **no NVENC**, so the optional recording uses x264 on the CPU in a separate process.
- **Batched inference.** One static batch-3 INT8 engine serves all three cameras ([gpu_detector.py](edgecount/gpu_detector.py)).
  - Letterboxing runs on the GPU.
  - All images are decoded and go through one `batched_nms` with a single device-to-host copy.
  - Full call for 3 frames at 640 px: 40.1 -> 20.3 ms.
- **Vectorised tracker.** [fasttrack.py](edgecount/fasttrack.py) is a NumPy re-implementation of Ultralytics ByteTrack.
  - Output is checked to be identical: same IDs, 0 px box difference over 1000 frames.
  - It is 1.5-5.4x faster ([results/bench/tracker_compare.txt](results/bench/tracker_compare.txt)).
- **Overlay off the hot path.** Drawing and encoding run in a render thread at the output frame rate. Counting never waits for them.
- **Single-threaded BLAS/OpenMP** in the service process. Idle OpenBLAS/OMP worker threads were spinning on 5 cores (531% CPU). Pinning them to one thread cut CPU from 96% to 31-35% at the same FPS, and cut latency p95 by half (table below).

Live robustness:

- **Reconnect.** A camera is reconnected with exponential back-off when its pipeline exits or when no frame arrives for `stall_s` (5 s).
- **Health.** Exit reasons are kept in health. `/api/health` returns 503 when any camera is down.
- **Bursty Wi-Fi.** Live sources keep a 3-frame ring, so delivery bursts over Wi-Fi do not build up latency.
- **Credentials.** They come from environment variables (`${CAM_USER}`) and are redacted from logs and health output.

### Quick start (live, Jetson + JetPack 6)

```bash
docker build -t edgecount:jetson .              # FROM ultralytics 8.3.49-jetson-jetpack6 (L4T R36.3)
B=3 SIZES=960 sh scripts/jetson/build_batch.sh  # batch-3 INT8 person+head engine (weights: scripts/train/, research-only)
docker run --rm --runtime nvidia -v $PWD:/app -w /app --entrypoint python3 edgecount:jetson \
  scripts/reid/export_osnet.py --arch osnet_x1_0  # OSNet -> TensorRT FP16 (torchreid MSMT17 weights)
CAM_HOST=<nvr-or-camera-address> docker compose -f docker-compose.live.yml up -d
# dashboard http://<jetson>:8080   health /api/health   Prometheus /metrics
```

No cameras at hand? [deploy/cameras/](deploy/cameras/) runs a mediamtx RTSP server (MIT) that loops the three
demo clips as `rtsp://<host>:8554/{entrance,corridor,atrium}`:
`cd deploy/cameras && docker compose up -d`. This is the setup the soak test used: the cameras ran on a second
Jetson and were streamed over Wi-Fi.

Offline / benchmark: `edgecount live --config configs/live/bench_3files_960.yaml --files --max-seconds 60
[--record out.mp4]` reads the same cameras from files as fast as possible.

### Live configuration

```yaml
engine: models/hp_960_b3/head_person_n_int8mm.engine  # batch = number of cameras
decode: {width: 1280, height: 720, hw: true}           # NVDEC + VIC
api_port: 8080
stall_s: 5                                             # no frame for 5 s -> reconnect
reid: {engine: models/reid/osnet_x1_0_msmt17_b16_fp16.engine, threshold: 0.7838, ttl_s: 28800, min_gap_s: 5}
cameras:
  - name: entrance
    uri: rtsp://${CAM_USER}:${CAM_PASS}@${CAM_HOST}:554/stream1  # ${VAR} read from the environment
    fps: 30
    max_fps: 15                  # NVDEC drops frames above this
    mode: body                   # body | head | auto
    coords: normalized
    roi: [[0, 0.3], [1, 0.3], [1, 1], [0, 1]]   # optional: detections outside are ignored
    lines:
      - {name: door, p1: [0.30, 0.82], p2: [0.52, 0.93], invert: true}  # IN = into the store
  - name: atrium
    uri: rtsp://${CAM_HOST}:8554/atrium
    mode: auto                   # head mode if the crowd is dense, else body (rule below)
    native_size: [1920, 1080]    # camera resolution, for the density rule
    lines: [...]
```

Full examples:

- [configs/live/store_3cams.yaml](configs/live/store_3cams.yaml): retail store, 3 cameras, ReID.
- [configs/live/store_3cams_noreid.yaml](configs/live/store_3cams_noreid.yaml)
- [configs/live/demo_3cams.yaml](configs/live/demo_3cams.yaml): the demo video.

Counting parameters per mode come from the frozen profiles in [edgecount/profiles.py](edgecount/profiles.py), the same code the tuner uses. They scale with the camera frame rate and height, and `profile_overrides` changes them per camera.

**Per-line directions.** Each line counts `in` and `out` separately. Stand on `p1`, look at `p2`: crossing from left to right is IN, and `invert: true` swaps it. Counts per camera and line are in `/api/state` and `/metrics` (`edgecount_line_total{camera,line,direction}`). Each crossing is also written to `events.jsonl`.

**Auto mode.**

- In the first 10 s, a camera measures crowd density: the median number of confident (>= 0.3) head detections per frame, divided by the frame's megapixels at the camera's native resolution.
- If density >= 55.19 heads/MPx, the camera uses head mode (count at the head, robust in dense crowds). Otherwise it uses body mode (count at the feet).
- The threshold was tuned on MOT15 + MOT20 only ([configs/tune/SELECTED.md](configs/tune/SELECTED.md), [scripts/tune/auto_mode.py](scripts/tune/auto_mode.py)).

**Returning visitors / cross-camera ReID** ([reid.py](edgecount/reid.py)):

- **Which tracks are embedded.** Body-mode tracks at least 96 px tall are embedded at their 3rd, 8th and 15th frame. This runs in a worker thread, so a slow ReID step never stalls counting.
- **Matching.** A visitor's averaged embedding is compared (cosine) with a gallery of earlier visitors.
  - A match above the threshold, at least `min_gap_s` after that visitor was last seen, is a `returning` event. If the match was seen on another camera, it is also counted as cross-camera.
  - Gallery entries expire after `ttl_s` (time decay).
- **Privacy mode** (always on): only 512-d embeddings and timestamps are kept, never face or body images (`stores_images: false` in the state).

## v3 results

All on Jetson Orin Nano 8 GB, L4T R36.3, `nvpmodel -q` = 15W, `edgecount:jetson` container with `--memory 5g`.

- Power is whole-board `VDD_IN` from tegrastats. It includes the idle research services on the device (idle about 3.1 W).
- Raw logs are in `results/raw/live_bench/`, `results/raw/soak/`, `results/reid/` and `results/test/`.

### Speed: 3 streams on one Orin Nano

The three Pexels clips are read as files as fast as the pipeline allows (`--files`, NVDEC decode, no 15 fps cap). Each run lasts 60 s, uses the person+head model and has all counting lines active.

Command:

`sh scripts/bench/live_bench.sh configs/live/bench_3files_960.yaml 60 TAG [--record runs/x.mp4]`

Columns:

- FPS is `fps_avg` per camera.
- Latency is from frame decoded to counted, p50 / p95 over the three cameras.

| Pipeline | Engine | FPS per stream | Infer p50 (batch) | Latency p50 / p95 ms | Board W | CPU | GPU | Log |
|---|---|---|---|---|---|---|---|---|
| v2 (thread per camera, Ultralytics tracker, batch 1) | 640 INT8 | 7.6 / 6.4 / 6.4 | n/a | e2e p50 132-160 | 4.8 | 41% | 29% | `v2_640` |
| v3, before the BLAS-thread fix | 640 INT8 b3 | 22.0 / 22.3 / 22.3 | 41.2 ms | 75-99 / 171-187 | 8.9 | 96% | 61% | `v3_640` |
| **v3** | 640 INT8 b3 | **22.7 / 23.0 / 23.0** | 41.9 ms | 55-74 / 65-86 | 7.7 | 35% | 58% | `v3_640_post` |
| **v3** | 960 INT8 b3 | **20.8 / 21.1 / 21.1** | 47.0 ms | 60-81 / 68-92 | 10.9 | 31% | 65% | `v3_960_post` |
| v3 + mosaic recorded (x264, CPU) | 960 INT8 b3 | 18.9 / 19.2 / 19.2 | 50.3 ms | 64-87 / 77-101 | 11.1 | 42% | 64% | `v3_960_post_rec` |
| v3 before fix, + recording | 640 / 960 | 18.8-19.1 / 18.2-18.4 | – | – | 8.8 / 12.0 | 97% | 62% / 58% | `v3_*_rec` |

The target was at least 15 FPS per stream for 3 streams with the person+head model. That is met, with a margin, at 640 and at 960, with or without recording.

In live use each camera is capped at 15 fps in the decoder (configurable). The headroom goes to ReID and to more cameras.

### Speed ablation, per component

| Change | Before | After | Measured with |
|---|---|---|---|
| Tracker: Ultralytics ByteTrack -> vectorised `fastbyte` (identical output) | 51.7 ms p50 (HT21-03, 497 boxes per frame) | 10.7 ms | `scripts/bench/tracker_compare.py`, [results/bench/tracker_compare.txt](results/bench/tracker_compare.txt) |
| Same, MOT20-05 / MOT20-01 / PETS09 | 43.0 / 10.9 / 2.3 ms | 8.0 / 2.9 / 1.5 ms | same |
| Detector post-processing: per-image NMS -> GPU letterbox + one batched NMS | 40.1 ms per 3-frame call (640) | 20.3 ms | `scripts/bench/gpu_detector_bench.py` |
| BLAS/OMP threads 6 -> 1 in the service | CPU 96%, latency p95 171-187 ms | CPU 35%, p95 65-86 ms | rows `v3_640` vs `v3_640_post` above |
| Overlay drawing (about 20 ms per frame in v2) -> render thread | on the counting path | off the path (counting FPS -1.8 to -2.2 with recording) | rows with / without `--record` |
| Decoder cap: NVDEC `drop-frame-interval` | `videorate` element failed to negotiate | frames dropped before the copy | RTSP smoke test |

### Live RTSP, 1 h soak with simulated cable pulls

Setup:

- worker7 ran the service (`configs/live/store_3cams.yaml`: 960 px engine, OSNet-x1.0 ReID, 3 cameras).
- worker1 ran the mediamtx camera simulator. The streams crossed the lab Wi-Fi.
- `scripts/soak/soak.sh` sampled `/api/state` and `docker stats` every 10 s and tegrastats every 5 s.
- Outages were injected from a third machine, on the camera host:
  - `docker pause` for 60 s: the network goes silent and the TCP sessions hang;
  - `docker restart` of the camera server;
  - `docker stop` for 120 s, then `start`: the cable-pull simulation.

Command:

`CAM_HOST=<host> sh scripts/soak/soak.sh configs/live/store_3cams.yaml 3700 soak1h`, then `python scripts/soak/soak_summary.py results/raw/soak/soak1h --outages 900:60:pause_60s 1802:0:camera_server_restart 2703:120:stop_120s_cable_pull`

Summary: [results/soak/soak1h_summary.json](results/soak/soak1h_summary.json).

| Measure | entrance | corridor | atrium |
|---|---|---|---|
| FPS outside outages, mean (decoder cap) | 15.0 (15) | 11.0 (12.5) | 12.1 (15) |
| Latency p50 / p95 at the end | 41 / 64 ms | 52 / 73 ms | 60 / 87 ms |
| Back to healthy after pause 60 s ended | 18 s | 18 s | 18 s |
| ... after camera server restart | 13 s | 13 s | 13 s |
| ... after 120 s stop ("cable pull") ended | 14 s | 14 s | 84 s |
| Reconnects in total (outside the outage windows) | 23 (0) | 23 (0) | 29 (1, at start-up) |

Recovery times are measured at the 10 s sampling interval.

Whole process:

- **Status:** `ok` in 293 of 318 samples. All 25 `degraded` samples fall in the outages or in the first sample.
- **RSS:** 1034 MB at the start and 1168 MB after 6 min (ReID gallery and allocator warm-up). It stepped to 1334 MB after the first outage, then stayed at **1345-1357 MB for the last 40 min**. Container memory was 1.15-1.17 GiB. No leak trend was visible at this length.
- **Board:** mean 11.5 W `VDD_IN`, CPU 25%, GPU 55%, RAM max 4.0 GB including the idle research services.
- **ReID:** 143 gallery entries at the end, 6349 returning events and 85 cross-camera events. The looping clips make most returning events genuine repeats of the same footage. Cross-camera events are false here, because the cameras show different people.

**The first soak attempt found a real bug** (raw log kept in `results/raw/soak/soak_watchdogbug/`). After the 60 s pause, none of the three cameras came back. The stall watchdog measured from the last frame *before* the outage, so it killed every new pipeline within 0.5 s, before RTSP could connect. Fixed in `gst_source.py` (and covered by a unit test), then the full hour was re-run. The table above is the re-run.

**Still open:**

- After the 120 s stop, the atrium camera needed 84 s. Its first attempts were killed by the 5 s stall rule before the first decodable frame arrived. The atrium clip is the largest stream, and NVDEC needs a keyframe.
- A longer grace period before a new pipeline's first frame (e.g. 15 s) should fix this. It is not implemented or tested yet.
- Corridor and atrium stay below their caps on Wi-Fi delivery: three 1080p streams relayed through one Wi-Fi camera host. In the file benchmark the same service reaches 21 FPS per stream.

### Method: auto body/head mode (frozen test, run once)

The setup is described in [Live configuration](#live-configuration). The rule and threshold were frozen in [configs/tune/SELECTED.md](configs/tune/SELECTED.md) before the test sequences were touched. They were then applied once:

- to all 7 MOT17 training sequences (170 crossings);
- to HT21-01..04 (840 crossings).

Command:

`python scripts/tune/auto_mode.py --specs ... --dets ... --body ... --head ... --apply 55.19 --out results/test/auto_mode_960.json` (tuning run: same without `--apply`)

Results: [results/test/auto_mode_960.json](results/test/auto_mode_960.json) and [auto_mode_1280.json](results/test/auto_mode_1280.json).

| Configuration | Tuning score (MOT15 + MOT20) | MOT17 all 7 | HT21 | Modes chosen on HT21-01/02/03/04 |
|---|---|---|---|---|
| v2 best single body config (960, body trk r200 stitch) | – | 78.2% | 9.8% | body for all |
| v2 head config (1280, head trk r200 stitch) | – | 46.5% | 93.1% | head for all |
| **auto, 960 px, threshold 55.19 (primary)** | 0.8854 | **78.2%** | 38.2% | body / body (54.3) / head (67.0) / body (53.0) |
| **auto, 1280 px, threshold 54.86 (secondary)** | 0.8852 | **76.5%** | **92.9%** | body / head (65.6) / head (70.9) / head (66.6) |

What this shows:

- **The auto rule fixes the "different configs" problem at 1280 px.** One frozen configuration gives 76.5% on MOT17 and 92.9% on HT21. MOT17 is just below 80%, so "above 80% on both" is still not met.
- **At 960 px, density is measured lower** (fewer small heads are detected). HT21-02 and HT21-04 fall 1-2 heads/MPx under the threshold, stay in body mode and over-count.
  - The two resolutions were tied on the tuning score, and 960 was declared primary before the test because it is faster.
  - The test result favours 1280. That is reported here, not used to re-select.
- **The rule rests on few dense tuning examples.** Only MOT20-05 is above the threshold on the tuning sets.
- **Directional counts.** Every row counts in and out separately per line. The scores use the sum of the absolute in and out errors (per-sequence values in the JSONs).

### Re-identification (returning visitors, cross-camera)

| Model (TensorRT FP16, batch 16) | Speed per crop | Market-1501 rank-1 / mAP | Threshold at 0.1% FPR (Market *train* pairs) | Market test TPR / FPR at that threshold | EPFL 6p cross-camera rank-1 / mAP | EPFL re-entry rank-1 | EPFL TPR / FPR at that threshold |
|---|---|---|---|---|---|---|---|
| OSNet-x0.25, MSMT17 weights | 0.36 ms | 46.4% / 22.4% | 0.7785 | 17.4% / 0.10% | 80.4% / 72.9% | 84% | 95.2% / 54.5% |
| **OSNet-x1.0, MSMT17 weights (deployed)** | 1.1 ms | **53.1% / 27.9%** | 0.7838 | 22.3% / 0.09% | **80.4% / 73.2%** | 80% | 97.9% / 58.6% |
| OSNet-x0.25, Market-trained (in-domain reference only) | – | 84.5% / 68.4% | – | – | – | – | – |

Notes on the table:

- **Market-1501 (cross-domain).** The weights never saw Market-1501. x1.0 was chosen over x0.25 on train-split TPR at 0.1% FPR (21.1% vs 17.1%) before the test split was scored.
  - Command: `python scripts/reid/eval_market.py --engine models/reid/osnet_x1_0_msmt17_b16_fp16.engine --fpr 0.001`
  - TensorRT matches PyTorch (cosine 0.99998).
  - Market-1501 is research-only: numbers only, no images in this repo.
- **EPFL Laboratory 6p** (4 overlapping cameras, 6 people, research use, Fleuret et al. TPAMI 2008).
  - Tracklets come from the deployed detector + tracker: 131 tracklets, 56 matched to ground-truth identities.
  - The matching uses a top-view calibration fitted from the ground truth (hit rate 89.3% within 12 grid units).
  - Re-entry = the same person returning to the same camera after leaving (25 queries).
  - Command: `python scripts/reid/eval_epfl.py --reid models/reid/osnet_x1_0_msmt17_b16_fp16.engine --threshold 0.7838`
- **What this means for a deployment.**
  - Ranking works: the right person is the first match 80% of the time across cameras.
  - The absolute threshold does not transfer from Market-1501 to these low-resolution (360x288), similarly dressed EPFL people. At 0.7838, 58.6% of different-person pairs also match.
  - A label-free self-calibration (negatives = people visible at the same time on one camera) put the threshold at 0.98, which matches almost nothing (TPR 0).
  - So the match threshold must be calibrated per site, on a few minutes of labelled pairs. Treat `returning` and cross-camera counts as estimates until that is done.
- **In the live demo**, the three clips loop: the entrance clip every 20 s, so its visitors really do return. Over the 80 s demo run (`results/live/demo_v3_state.json`) the service logged:
  - 72 returning events;
  - 8 cross-camera events. These are false, because the clips show different people.

---

# History: v1 and v2 (single-pipeline) documentation

The sections below describe the v1/v2 `edgecount run` pipeline. It is still available for offline
analysis (zones, dwell, heatmaps). The v1 demo video was replaced by the v3 one.

**Measured on a Jetson Orin Nano 8 GB (L4T R36.3, `nvpmodel` 15W, the highest mode on this image):**
24.6 FPS for one 1080p stream with TensorRT FP16 (e2e latency p50 33.5 ms, 5.6 W board power), 47.5 FPS
aggregate over 2 streams with INT8. FP16 keeps the PyTorch accuracy (person AP50-95 0.525 on COCO);
the INT8 engine is faster but loses 10.7 AP points. Counting accuracy on MOT17 is **72%**, below the
90% target of a typical client brief; see [Results](#results) and [Limitations](#limitations).

## Architecture (v1/v2 pipeline)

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

## Quick start (v1/v2 pipeline, Jetson, JetPack 6)

```bash
git clone <this repo> edgecount && cd edgecount
scripts/download_demo_media.sh                      # three Pexels clips into media_in/ (not committed)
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

## Configuration (v1/v2 pipeline)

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

## Results (v1/v2)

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

**v3 live dashboard** ([edgecount/dashboard/live.html](edgecount/dashboard/live.html), served by `edgecount live` on
`api_port`):

- one tile per camera with a 2 Hz JPEG snapshot of the overlay;
- per-line in/out counts, FPS, latency and health;
- the latest events and the ReID counters.

The page has no external assets.

![v3 live dashboard during the soak test](docs/dashboard_live.png)

*Screenshot taken during the 1 h soak: 3 RTSP cameras, minute 14. The corridor and entrance clips loop every
12 s and 20 s, so "returning person" fires on the same people coming round again.*

The v1/v2 dashboard is below:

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

v3:

- **Auto mode.** The frozen auto-mode configuration reaches 76.5% on MOT17 and 92.9% on HT21 (1280 px), or 78.2% / 38.2% at the primary 960 px. No single frozen configuration is above 80% on both datasets.
  - The density threshold rests on one dense tuning sequence (MOT20-05).
  - The mode is decided once, in the first 10 s. A camera whose crowd level changes during the day keeps the mode it started with. A periodic re-decision is not implemented.
- **ReID needs per-site calibration.** Rank-1 is 80% across the EPFL cameras, but the threshold taken from Market-1501 accepts 58.6% of different-person pairs there.
  - Returning-visitor and cross-camera numbers are estimates until the threshold is set on labelled pairs from the site.
  - Only body-mode cameras are re-identified, since head boxes are too small.
  - The MSMT17-trained weights are for research use. A commercial deployment needs ReID weights with a commercial licence.
- **Speed numbers are for file input.** The 3-stream speed numbers read files as fast as possible. On live RTSP over Wi-Fi, the soak measured 15.0 / 11.0 / 12.1 FPS: the 15 fps cap was reached on the entrance camera only.
- **Slow first frame after a long outage.** A camera whose first frame takes longer than `stall_s` after a reconnect is retried until it arrives. The atrium needed 84 s after the 120 s stop.
  - No NVENC on the Orin Nano, so recording costs about 2 FPS per stream and 7-11% CPU (x264).
- **Simulated cameras.** The cameras were simulated by mediamtx re-streaming Pexels clips from a second Jetson over Wi-Fi, not real IP cameras. "Cable pull" was simulated by pausing and stopping the camera container.

v1/v2:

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
- v2: the person+head model tracked heads and bodies in Python, so it missed the 15 FPS overlay target at 640 (14.7 FPS). Fixed in v3: vectorised tracker, overlay in a render thread.
- The `ultralytics:latest-jetson-jetpack6` image does not run on L4T R36.3 (`device kernel image is invalid`),
  so the image is pinned to 8.3.49 (last R36.3 build). Its OpenCV has no GStreamer, so the v1/v2 `run`
  pipeline uses FFmpeg (CPU decode) for RTSP. v3 `live` decodes with NVDEC through a `gst-launch` subprocess
  instead, and was tested on RTSP streams, including reconnects.
- v1: throughput was CPU-bound beyond two 1080p streams (about 48 FPS aggregate, COCO model, no overlay).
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
- Demo footage: Pexels License (Anvar Tushakov, Engin Akyurt, Casey Whalen), details in [media/SOURCES.md](media/SOURCES.md).
- OSNet ([edgecount/osnet.py](edgecount/osnet.py)) is re-implemented after torchreid (MIT). The MSMT17-trained weights come from the torchreid model zoo; they are downloaded by the export script and not committed.
- Market-1501 and EPFL multi-camera pedestrians: research use, not redistributed; only our numbers are included.
- mediamtx (camera simulator): MIT; the image is pulled, not bundled.
  The raw clips are not committed; `media/demo.*` are EdgeCount's annotated output.
