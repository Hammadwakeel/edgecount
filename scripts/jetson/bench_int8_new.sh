#!/bin/sh
# Same-board headless benchmark of the FP16 engine and the improved INT8 engines (1500 frames, tegrastats 200 ms).
set -u
OUT=results/raw
CLIP=media_in/pexels_20597684_mall_atrium.mp4
dr() { sudo -n docker run --rm --runtime nvidia --ipc host -v "$PWD":/app -w /app --entrypoint python3 edgecount:jetson "$@"; }
cp models/scan/minmax_fp16_0_1_2.engine models/yolo11n_int8mm.engine
cp models/scan/int8_minmax.engine models/yolo11n_int8m.engine
for e in fp16:models/yolo11n_fp16.engine int8m:models/yolo11n_int8m.engine int8mm:models/yolo11n_int8mm.engine; do
  tag=w7_${e%%:*}; w=${e#*:}
  tegrastats --interval 200 --logfile "$OUT/tegrastats_$tag.log" & tp=$!
  dr scripts/bench/bench_run.py --weights "$w" --clip "$CLIP" --streams 1 --max-frames 1500 --tag "$tag" > "$OUT/stdout_$tag.log" 2>&1
  kill $tp; wait $tp 2>/dev/null
  tail -1 "$OUT/stdout_$tag.log" | cut -c1-300
done
echo BENCH_DONE
