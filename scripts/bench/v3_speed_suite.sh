#!/bin/sh
# v3 speed table on one Orin Nano: 3 file cameras, 60 s each, v3 live service (640/960, with and without the
# recorded mosaic) and the v2 pipeline on the same three clips. Results in results/raw/live_bench/.
set -u
S=${S:-60}
sh scripts/bench/live_bench.sh configs/live/bench_3files.yaml $S v3_640
sh scripts/bench/live_bench.sh configs/live/bench_3files.yaml $S v3_640_rec --record runs/v3_640_rec.mp4
sh scripts/bench/live_bench.sh configs/live/bench_3files_960.yaml $S v3_960
sh scripts/bench/live_bench.sh configs/live/bench_3files_960.yaml $S v3_960_rec --record runs/v3_960_rec.mp4
[ "${SKIP_V2:-0}" = 1 ] && { echo SUITE_DONE; exit 0; }
OUT=results/raw/live_bench
sudo -n rm -f $OUT/v2_640.tegrastats.log
sudo -n tegrastats --interval 1000 --logfile $OUT/v2_640.tegrastats.log &
sudo -n docker run --rm --runtime nvidia --ipc=host --memory 5g -e PYTHONPATH=/app -v "$PWD":/app -w /app \
  --entrypoint python3 edgecount:jetson -m edgecount.cli run --config configs/live/bench_3files_v2.yaml \
  --max-frames 1200 --no-video --output runs/bench_3files_v2 > $OUT/v2_640.json 2> $OUT/v2_640.err
echo "exit $?" >> $OUT/v2_640.err
sudo -n pkill -f "[t]egrastats --interval 1000 --logfile $OUT/v2_640" 2>/dev/null
echo SUITE_DONE
