#!/usr/bin/env bash
# Full measurement chain on the Jetson host (repo root). Assumes data/coco prepared, engines built
# and media_in/ downloaded. Logs go to results/raw/.
set -euo pipefail
DOCKER=${DOCKER:-docker}
export DOCKER
IMG=${IMG:-edgecount:jetson}
dr() { $DOCKER run --rm --runtime nvidia --ipc host -v "$PWD":/app -w /app --entrypoint python3 "$IMG" "$@"; }
de() { $DOCKER run --rm --runtime nvidia --ipc host -v "$PWD":/app -w /app "$IMG" "$@"; }

echo "== benchmarks"; scripts/jetson/bench_all.sh
echo "== demo videos (TensorRT INT8, annotated, H.264)"
de run --config configs/demo_corridor.yaml
de run --config configs/demo_atrium.yaml
echo "== COCO mAP"; dr scripts/coco/eval_map.py
echo "== MOT17 counting"
for t in int8:models/yolo11n_int8.engine fp16:models/yolo11n_fp16.engine pt:models/yolo11n.pt; do
  dr scripts/mot/count_eval.py --weights "${t#*:}" --tag "${t%%:*}"
done
echo ALL_DONE
