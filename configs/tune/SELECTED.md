# Settings chosen on the tuning sets (MOT15 static + MOT20), frozen before the test runs

Selection score = mean of MOT15 and MOT20 counting accuracy (`scripts/tune/rank.py`), COCO YOLO11n detections.

Body mode (grid 4, `results/tune/body4_*`): 1280 input, ByteTrack track_buffer 90, match_thresh 0.9,
track_low_thresh 0.05, new_track_thresh 0.3, detector conf 0.05, rearm 100 px (at 1080p), tracklet stitching
delay 60 / gap 60 frames (at 30 fps), motion gate 1.0 box heights, ambiguity margin 0.2, min tracklet 10
frames, max cost 1.0, no appearance term. Score 0.8432 (MOT15 0.9118, MOT20 0.7745); the untuned baseline
at 1280 scores 0.7324 (MOT15 0.9118, MOT20 0.5531), at 640 0.5493 (0.9118 / 0.1868... see body_mot20_640).

Rejected on the tuning sets: count_once (PETS09 people really turn back: 0.68 on MOT15), loose stitching
(motion gate 2.5, no ambiguity test: thousands of false links in MOT20, accuracy falls to 0.35), HSV
appearance in the stitching cost (slightly worse than motion only), BoT-SORT without camera motion
compensation (same as ByteTrack), 960 input (MOT20 0.52 vs 0.77).

Test ablation rows: `configs/test/ablation_body.json`.

## Person+head model (CrowdHuman), tuning grids head, head2, fused (`results/tune/head*_`, `fused_*`)

Best per mode by the same score: body `body_r200_trk_stitchT_noapp` at 960 (0.8233: MOT15 0.9412, MOT20
0.7053); head `head_r200_trk_stitchT_noapp` at 1280 (0.7513: 0.7059 / 0.7967); fused
`fused_foot_r200_trk_relink` at 960 (0.7914: 0.9706 / 0.6123). Overall best on the tuning sets remains the
COCO body configuration at 1280 (0.8432). The fused mode did not beat body mode on MOT20 (identity merges
in very dense crowds), the appearance relinker helped fused mode with rearm 200 but hurt body mode at 1280.

Test rows (`configs/test/ablation_hp.json`, frozen before the test run): body / head / fused x
{default tracker, tuned tracker, tuned tracker + rearm + stitching (+ relink for fused)}, at 640, 960 and
1280 with the INT8 (MinMax, FP16 blocks 0-2) engines of the person+head model.

## Auto counting mode (v3), frozen 2026-12-25 before applying it to the test sequences

`scripts/tune/auto_mode.py`: density = median confident (>= 0.3) head detections per frame over the first 10 s,
per megapixel. Head mode (`head_r200_trk_stitchT_noapp`) if density >= threshold, else body mode
(`body_r200_trk_stitchT_noapp`). Threshold tuned on MOT15 + MOT20 only: 55.19 heads/MPx at 960 px (tuning score
0.8854: MOT15 0.9412, MOT20 0.8296), 54.86 at 1280 px (0.8852). Primary profile: **960 px, threshold 55.19**
(same score, faster); 1280 px with 54.86 is reported as secondary. Caveat: only MOT20-05 lies above the threshold
on the tuning sets, so the rule rests on few dense examples. The idea of switching modes came from the v2 test
results; the threshold itself uses tuning data only.
