#!/bin/sh
# 1 h soak of the live service on RTSP cameras: starts the container, samples /api/state and container memory
# every 10 s, logs tegrastats, stops after SECONDS. Camera outages are injected from outside (see README).
# Usage: CAM_HOST=<camera host> sh scripts/soak/soak.sh configs/live/store_3cams.yaml 3600 TAG
set -u
CFG=$1; SEC=$2; TAG=$3
OUT=results/raw/soak/$TAG; mkdir -p $OUT runs
sudo -n docker rm -f ec_soak >/dev/null 2>&1
sudo -n docker run -d --name ec_soak --runtime nvidia --ipc=host --network host --memory 5g -e PYTHONPATH=/app \
  -e CAM_HOST="$CAM_HOST" -v "$PWD":/app -w /app --entrypoint python3 edgecount:jetson -m edgecount.cli live \
  --config "$CFG" --max-seconds "$SEC" > /dev/null
nvpmodel -q 2>/dev/null | head -1 > $OUT/nvpmodel.txt
sudo -n tegrastats --interval 5000 --logfile $OUT/tegrastats.log &
t0=$(date +%s)
while sudo -n docker ps -q -f name=ec_soak | grep -q .; do
  now=$(date +%s)
  st=$(curl -s -m 3 http://127.0.0.1:8080/api/state || echo '{}')
  mem=$(sudo -n docker stats --no-stream --format '{{.MemUsage}}' ec_soak 2>/dev/null | cut -d/ -f1)
  echo "{\"t\": $((now - t0)), \"container_mem\": \"$mem\", \"state\": $st}" >> $OUT/samples.jsonl
  sleep 10
done
sudo -n tegrastats --stop 2>/dev/null; sudo -n pkill -f "[t]egrastats --interval 5000 --logfile $OUT/" 2>/dev/null
sudo -n docker logs ec_soak > $OUT/container.log 2>&1
sudo -n docker rm -f ec_soak > /dev/null 2>&1
echo SOAK_DONE
