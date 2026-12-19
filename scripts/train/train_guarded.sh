#!/bin/sh
# Train the person+head detector on a Jetson without letting it starve the board: CUDA memory is not
# counted by docker --memory, so a watchdog stops the container when MemAvailable falls below a floor.
# Resumes from last.pt after an interruption (up to 3 restarts). Usage: scripts/train/train_guarded.sh NAME [args]
set -u
NAME=$1; shift
FLOOR_MB=${FLOOR_MB:-700}
for try in 1 2 3 4; do
  sudo -n docker run --rm --name ec_train --runtime nvidia --ipc=host --memory 5g --memory-swap 5g \
    -e YOLO_AUTOINSTALL=false -v "$PWD":/app -w /app --entrypoint python3 edgecount:jetson \
    scripts/train/train_head_person.py --name "$NAME" "$@" >> "data/train_$NAME.log" 2>&1 &
  sleep 15
  while sudo -n docker ps -q -f name=ec_train | grep -q .; do
    avail=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
    if [ "$avail" -lt "$FLOOR_MB" ]; then
      echo "WATCHDOG: MemAvailable ${avail} MB < ${FLOOR_MB} MB, stopping $(date)"
      sudo -n docker kill ec_train > /dev/null
    fi
    sleep 1
  done
  last=runs/train/$NAME/weights/last.pt
  if [ -f "results/raw/train_$NAME.json" ] && [ "results/raw/train_$NAME.json" -nt "$last" ]; then
    echo "TRY $try DONE $(date)"; break
  fi
  echo "TRY $try STOPPED $(date)"
done
echo CHAIN_END
