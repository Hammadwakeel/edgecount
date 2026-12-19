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
