#!/bin/sh
# v3: static batch-B engines of the person+head model (one inference for B cameras), same INT8 recipe as v2
# (MinMax, FP16 blocks 0-2, 300 CrowdHuman train images). Usage: B=3 SIZES="640 960" sh build_batch.sh
set -u
B=${B:-3}
SIZES=${SIZES:-"640 960"}
W=${W:-runs/train/head_person_n_full/weights/best.pt}
dr() { sudo -n docker run --rm --runtime nvidia --ipc=host --memory 5g -e YOLO_AUTOINSTALL=false -v "$PWD":/app -w /app --entrypoint python3 edgecount:jetson "$@"; }
for sz in $SIZES; do
  d=models/hp_${sz}_b$B; mkdir -p $d; cp "$W" $d/head_person_n.pt
  dr scripts/jetson/export_engines.py --weights head_person_n.pt --imgsz $sz --batch $B --out $d \
    --log results/raw/export_log_hp_b$B.json --only onnx 2>&1 | tail -1 | cut -c1-120
  dr scripts/jetson/build_trt.py --onnx $d/head_person_n.onnx --imgsz $sz --precision int8 --calibrator minmax --obey \
    --fp16-layers '^/model\.(0|1|2)/' --calib-list data/ch_calib.txt --out $d/head_person_n_int8mm.engine \
    --log results/raw/export_log_hp_b$B.json --tag "int8mm_${sz}_b$B" 2>&1 | tail -1 | cut -c1-120
done
echo BUILD_BATCH_DONE
