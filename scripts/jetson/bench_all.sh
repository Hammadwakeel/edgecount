#!/usr/bin/env bash
# Run on the Jetson host from the repo root. Benchmarks every engine with tegrastats power logging.
#   IMG=edgecount:jetson CLIP=media_in/pexels_20597684_mall_atrium.mp4 scripts/jetson/bench_all.sh
set -euo pipefail
IMG=${IMG:-edgecount:jetson}
CLIP=${CLIP:-media_in/pexels_20597684_mall_atrium.mp4}
FRAMES=${FRAMES:-1500}
OUT=results/raw
mkdir -p "$OUT"
DOCKER=${DOCKER:-docker}

dr() { $DOCKER run --rm --runtime nvidia --ipc host -v "$PWD":/app -w /app --entrypoint python3 "$IMG" "$@"; }

with_power() {  # with_power <tag> <cmd...>: tegrastats (200 ms) around a command
  local tag=$1; shift
  tegrastats --interval 200 --logfile "$OUT/tegrastats_$tag.log" &
  local tp=$!
  "$@" | tee "$OUT/stdout_$tag.log"
  kill "$tp"; wait "$tp" 2>/dev/null || true
}

# environment record
{
  echo "date_epoch=$(date +%s)"; echo "tz_offset=$(date +%z)"
  echo "nvpmodel=$(nvpmodel -q 2>/dev/null | head -1)"
  echo "l4t=$(head -1 /etc/nv_tegra_release)"
  echo "model=$(tr -d '\0' </proc/device-tree/model)"
  echo "image=$IMG $($DOCKER image inspect --format '{{index .RepoDigests 0}}' "$IMG" 2>/dev/null || true)"
} > "$OUT/env_host.txt"
dr -m edgecount check > "$OUT/env_container.json"

# idle baseline (30 s)
tegrastats --interval 200 --logfile "$OUT/tegrastats_idle.log" & tp=$!; sleep 30; kill $tp; wait $tp 2>/dev/null || true

for e in "pt:models/yolo11n.pt" "onnx:models/yolo11n.onnx" "fp16:models/yolo11n_fp16.engine" "int8:models/yolo11n_int8.engine"; do
  tag=${e%%:*}; w=${e#*:}
  [ -f "$w" ] || { echo "skip $tag ($w missing)"; continue; }
  with_power "1x_$tag" dr scripts/bench/bench_run.py --weights "$w" --clip "$CLIP" --streams 1 --max-frames "$FRAMES" --tag "1x_$tag"
  sleep 15  # cool-down between runs
done
BEST=${BEST:-models/yolo11n_int8.engine}
for n in 2 4; do
  with_power "${n}x_best" dr scripts/bench/bench_run.py --weights "$BEST" --clip "$CLIP" --streams $n --max-frames "$FRAMES" --tag "${n}x_best"
  sleep 15
done
echo done
