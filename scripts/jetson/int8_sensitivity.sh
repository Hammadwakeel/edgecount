#!/bin/sh
# INT8 per-block sensitivity scan for YOLO11n (run on a Jetson from the repo root, inside nothing:
# it starts the EdgeCount container per step). Each step keeps ONE block group in FP16 (OBEY
# constraints), the rest INT8, and measures COCO mAP on the 300 *calibration* images (calib.yaml),
# so the 4700-image evaluation split stays untouched until the final mixed-precision engine.
set -u
OUT=results/raw/int8_scan
mkdir -p "$OUT" models/scan
dr() { sudo -n docker run --rm --runtime nvidia --ipc=host -e YOLO_AUTOINSTALL=false -v "$PWD":/app -w /app --entrypoint python3 edgecount:jetson "$@"; }
scan() {  # tag calibrator regex
  tag=$1; cal=$2; rx=$3
  if [ -n "$rx" ]; then
    dr scripts/jetson/build_trt.py --precision int8 --calibrator "$cal" --obey --fp16-layers "$rx" \
      --out "models/scan/$tag.engine" --log "$OUT/build.json" --tag "$tag" > "$OUT/build_$tag.log" 2>&1
  else
    dr scripts/jetson/build_trt.py --precision int8 --calibrator "$cal" \
      --out "models/scan/$tag.engine" --log "$OUT/build.json" --tag "$tag" > "$OUT/build_$tag.log" 2>&1
  fi || { echo "$tag build failed"; tail -3 "$OUT/build_$tag.log"; return; }
  dr scripts/coco/eval_map.py --data data/coco/calib.yaml --models "models/scan/$tag.engine" --out "$OUT" 2>/dev/null | tail -1 | cut -c1-200
}
dr scripts/coco/eval_map.py --data data/coco/calib.yaml --models models/yolo11n_fp16.engine --out "$OUT" 2>/dev/null | tail -1 | cut -c1-200
scan int8_entropy entropy ""
scan int8_minmax minmax ""
for g in "0|1|2" "3|4" "5|6" "7|8" "9|10" "11|12|13" "14|15|16" "17|18|19" "20|21|22" "23"; do
  tag="fp16_$(echo "$g" | tr '|' '_')"
  scan "$tag" "${CAL:-entropy}" "^/model\.($g)/"
done
echo SCAN_DONE
