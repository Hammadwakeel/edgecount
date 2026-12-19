# Evaluation protocol (frozen 2026-12-19, before any detector run on the test sequences)

| Role | Data | Used for |
|---|---|---|
| Detector training | CrowdHuman train01-03 (15,000 images) | person + head YOLO11n |
| Detector early stopping | first 500 CrowdHuman val images | `val` split during training |
| Detector test | remaining 3,870 CrowdHuman val images | person / head AP, reported once |
| Counting tuning | MOT15 PETS09-S2L1, TUD-Stadtmitte, TUD-Campus (`configs/tune/mot15.yaml`); MOT20-01/02/03/05 (`configs/tune/mot20.yaml`) | every tracker / stitching / counting setting |
| Counting test | MOT17-02/04/05/09/10/11/13 (`configs/test/mot17_all.yaml`); HT21-01..04 (`configs/test/ht21.yaml`) | reported once, per sequence and pooled |
| INT8 sensitivity | the 300 COCO calibration images | choosing FP16 layers |
| INT8 test | the 4,700 COCO evaluation images | person AP, reported once |

Rules
* Counting lines on the test sequences follow one uniform rule per dataset (see the YAML headers) chosen from the
  scene type, not from detector output. Ground-truth counts come from the GT trajectories crossing the same line
  with the same counter (hysteresis 5 px).
* MOT17-05/10/11/13 have a moving camera. They were the suggested tuning sequences, but an image line is not a
  fixed place in the world there, so tuning moved to static MOT15/MOT20 and they became extra test sequences
  (reported separately from the static ones).
* Counting accuracy = 1 - sum(|in error| + |out error|) / sum(true in + true out), pooled over sequences; also per
  sequence. Tracking: HOTA / IDF1 / MOTA with TrackEval (`scripts/eval/run_trackeval.py`) on MOT17.
* The earlier 72.0% baseline (MOT17-02/04/09, 50 crossings) was measured before this protocol and stays in the
  table as the reference.
* SCUT-HEAD is not used: it labels heads only, and training a joint person+head model on images without
  person boxes would teach it that visible people are background.
