#!/bin/sh
# Stage 2 of the INT8 study: combinations suggested by the scan (still scored on the 300 calibration images),
# then the 4700-image evaluation split for the chosen engines only.
set -u
OUT=results/raw/int8_scan
dr() { sudo -n docker run --rm --runtime nvidia --ipc=host --memory 5g -e YOLO_AUTOINSTALL=false -v "$PWD":/app -w /app --entrypoint python3 edgecount:jetson "$@"; }
b() {  # tag calibrator regex
  dr scripts/jetson/build_trt.py --precision int8 --calibrator "$2" --obey --fp16-layers "$3" \
    --out "models/scan/$1.engine" --log "$OUT/build.json" --tag "$1" > "$OUT/build_$1.log" 2>&1 || echo "$1 build failed"
  dr scripts/coco/eval_map.py --data data/coco/calib.yaml --models "models/scan/$1.engine" --out "$OUT" 2>/dev/null | tail -1
}
b minmax_fp16_0_1_2 minmax '^/model\.(0|1|2)/'
b minmax_fp16_0 minmax '^/model\.0/'
b entropy_fp16_0 entropy '^/model\.0/'
echo STAGE2_DONE
