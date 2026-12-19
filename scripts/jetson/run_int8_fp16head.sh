#!/usr/bin/env bash
# INT8 engine with the YOLO11 Detect head (model.23) kept in FP16, then its mAP, benchmark (with power)
# and counting accuracy; plus a 1280 px PyTorch counting ablation. Run on the Jetson host, repo root.
set -euo pipefail
DOCKER=${DOCKER:-docker}
IMG=${IMG:-edgecount:jetson}
CLIP=${CLIP:-media_in/pexels_20597684_mall_atrium.mp4}
OUT=results/raw
dr() { $DOCKER run --rm --runtime nvidia --ipc host -v "$PWD":/app -w /app --entrypoint python3 "$IMG" "$@"; }
dr scripts/jetson/build_trt.py --onnx models/yolo11n.onnx --precision int8 --out models/yolo11n_int8h.engine \
  --fp16-layers '/model\.23/' --tag int8_fp16head
dr scripts/coco/eval_map.py --models models/yolo11n_int8h.engine
sleep 15
tegrastats --interval 200 --logfile "$OUT/tegrastats_1x_int8h.log" & tp=$!
dr scripts/bench/bench_run.py --weights models/yolo11n_int8h.engine --clip "$CLIP" --streams 1 --max-frames 1500 \
  --tag 1x_int8h | tee "$OUT/stdout_1x_int8h.log"
kill $tp; wait $tp 2>/dev/null || true
dr scripts/mot/count_eval.py --weights models/yolo11n_int8h.engine --tag int8h
dr scripts/mot/count_eval.py --weights models/yolo11n.pt --imgsz 1280 --tag pt1280_ablation
echo ALL_DONE
