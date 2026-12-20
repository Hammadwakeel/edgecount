#!/bin/sh
# FPS with overlay + H.264 for the person+head model (INT8mm), body and fused counting, 900 frames.
cd ~/portfolio/edgecount/repo
mk() {  # name weights imgsz counting-yaml
  sed -e "s#weights: models/yolo11n_fp16.engine#weights: $2#" -e "s#imgsz: 640#imgsz: $3#" -e "s#classes: \[0\]#classes: [0, 1]#" -e "s#dir: runs/demo_atrium#dir: runs/bench_$1#" configs/demo_atrium.yaml > configs/bench/$1.yaml
  printf "%b" "$4" >> configs/bench/$1.yaml
}
TR="tracker:\n  type: bytetrack\n  params: {track_buffer: 90, match_thresh: 0.9, track_low_thresh: 0.05, new_track_thresh: 0.3}\n"
FU="counting:\n  mode: fused\n  relink: {radius: 0.5, max_gap_frames: 30, min_similarity: 0.8}\n"
BO="counting:\n  mode: body\n  use_appearance: false\n  stitch: {delay_frames: 60, max_gap_frames: 60, motion_gate: 1.0, ambiguity_margin: 0.2, min_tracklet_frames: 10, max_cost: 1.0}\n"
for sz in 640 960 1280; do
  mk ovhp_${sz}_fused models/hp_$sz/head_person_n_int8mm.engine $sz "$FU"
  mk ovhp_${sz}_body models/hp_$sz/head_person_n_int8mm.engine $sz "$BO"
done
for n in ovhp_640_fused ovhp_960_fused ovhp_1280_fused ovhp_960_body ovhp_640_body ovhp_1280_body; do
  sed -i "/^tracker:/,/^  type: bytetrack/d" configs/bench/$n.yaml; printf "%b" "$TR" >> configs/bench/$n.yaml
  tegrastats --interval 200 --logfile results/raw/tegrastats_$n.log & tp=$!
  sudo -n docker run --rm --runtime nvidia --ipc=host --memory 5g -e YOLO_AUTOINSTALL=false -e PYTHONPATH=/app -v $PWD:/app -w /app edgecount:jetson run --config configs/bench/$n.yaml --max-frames 900 > results/raw/stdout_$n.log 2>&1
  echo "$n exit $?"
  kill $tp
  python3 -c "import json,sys; s=json.load(open(sys.argv[1])); src=s[\"sources\"][0]; print(sys.argv[2], {k: src.get(k) for k in (\"fps\",\"e2e_ms_p50\",\"e2e_ms_p95\",\"loop_ms_p50\",\"frames\")})" runs/bench_$n/summary.json $n
done
echo OVHP_DONE
