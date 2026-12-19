#!/bin/sh
# FPS with overlay + H.264 video (the production path), 900 frames of the atrium clip, per engine/profile.
cd ~/portfolio/edgecount/repo
mkdir -p configs/bench results/raw
mk() {  # name weights imgsz extra-yaml
  sed -e "s#weights: models/yolo11n_fp16.engine#weights: $2#" -e "s#imgsz: 640#imgsz: $3#" -e "s#dir: runs/demo_atrium#dir: runs/bench_$1#" configs/demo_atrium.yaml > configs/bench/$1.yaml
  [ -n "$4" ] && printf "%b" "$4" >> configs/bench/$1.yaml
}
ST="counting:\n  stitch: {delay_frames: 60, max_gap_frames: 60, motion_gate: 1.0, ambiguity_margin: 0.2, min_tracklet_frames: 10, max_cost: 1.0}\n  use_appearance: true\n"
mk ov_640_fp16 models/yolo11n_fp16.engine 640 ""
mk ov_640_int8mm models/yolo11n_int8mm.engine 640 ""
mk ov_1280_fp16 models/1280/yolo11n_fp16.engine 1280 ""
mk ov_1280_int8mm models/1280/yolo11n_int8mm.engine 1280 ""
mk ov_1280_int8mm_stitch models/1280/yolo11n_int8mm.engine 1280 "$ST"
mk ov_960_fp16 models/960/yolo11n_fp16.engine 960 ""
mk ov_960_int8mm models/960/yolo11n_int8mm.engine 960 ""
mk ov_640_int8mm_stitch models/yolo11n_int8mm.engine 640 "$ST"
for n in ov_960_fp16 ov_960_int8mm ov_1280_int8mm_stitch ov_640_int8mm_stitch; do
  tegrastats --interval 200 --logfile results/raw/tegrastats_$n.log & tp=$!
  sudo -n docker run --rm --runtime nvidia --ipc=host --memory 5g -e YOLO_AUTOINSTALL=false -e PYTHONPATH=/app -v $PWD:/app -w /app edgecount:jetson run --config configs/bench/$n.yaml --max-frames 900 > results/raw/stdout_$n.log 2>&1
  kill $tp
  python3 -c "import json,sys; s=json.load(open(sys.argv[1])); src=s[\"sources\"][0]; print(sys.argv[2], {k: src.get(k) for k in (\"fps\",\"e2e_ms_p50\",\"e2e_ms_p95\",\"loop_ms_p50\",\"frames\")})" runs/bench_$n/summary.json $n
done
echo OVERLAY_DONE
