#!/bin/sh
# 3-stream throughput: edgecount live --files on CONFIG for SECONDS, tegrastats logged alongside.
# Usage: sh scripts/bench/live_bench.sh CONFIG SECONDS TAG [extra live args, e.g. --record runs/x.mp4]
set -u
CFG=$1; SEC=$2; TAG=$3; shift 3
OUT=results/raw/live_bench; mkdir -p $OUT runs
nvpmodel -q 2>/dev/null | head -1 > $OUT/$TAG.nvpmodel.txt
sudo -n rm -f $OUT/$TAG.tegrastats.log
sudo -n tegrastats --interval 1000 --logfile $OUT/$TAG.tegrastats.log &
sudo -n docker run --rm --runtime nvidia --ipc=host --memory 5g --name ec_bench -e PYTHONPATH=/app \
  -v "$PWD":/app -w /app --entrypoint python3 edgecount:jetson -m edgecount.cli live --config "$CFG" \
  --files --max-seconds "$SEC" --no-api "$@" > $OUT/$TAG.json 2> $OUT/$TAG.err
echo "exit $?" >> $OUT/$TAG.err
sudo -n tegrastats --stop
sudo -n pkill -f "[t]egrastats --interval 1000 --logfile $OUT/$TAG" 2>/dev/null
echo BENCH_DONE
