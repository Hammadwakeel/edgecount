#!/bin/sh
# After training: engines for the person+head model at 640/960/1280 (FP16 + INT8 MinMax with FP16 blocks 0-2,
# calibrated on 300 CrowdHuman *train* images), then detection dumps on the TUNING sets.
set -u
W=${W:-runs/train/head_person_n_full/weights/best.pt}
dr() { sudo -n docker run --rm --runtime nvidia --ipc=host --memory 5g -e YOLO_AUTOINSTALL=false -v "$PWD":/app -w /app --entrypoint python3 edgecount:jetson "$@"; }
python3 - <<'PY'
import random
from pathlib import Path
imgs = sorted(Path("data/crowdhuman_yolo/images/train").iterdir())
random.Random(0).shuffle(imgs)
Path("data/crowdhuman_yolo/calib.txt").write_text("".join(f"./images/train/{p.name}\n" for p in imgs[:300]))
PY
for sz in 640 960 1280; do
  d=models/hp_$sz; mkdir -p $d; cp "$W" $d/head_person_n.pt
  dr scripts/jetson/export_engines.py --weights head_person_n.pt --imgsz $sz --out $d --log results/raw/export_log_hp.json --only onnx fp16 2>&1 | tail -1 | cut -c1-120
  dr scripts/jetson/build_trt.py --onnx $d/head_person_n.onnx --imgsz $sz --precision int8 --calibrator minmax --obey \
    --fp16-layers '^/model\.(0|1|2)/' --calib-list data/crowdhuman_yolo/calib.txt --out $d/head_person_n_int8mm.engine \
    --log results/raw/export_log_hp.json --tag "int8mm_$sz" 2>&1 | tail -1 | cut -c1-120
  for spec in mot15 mot20; do
    dr scripts/tune/dump_dets.py --spec configs/tune/$spec.yaml --weights $d/head_person_n_fp16.engine --imgsz $sz --tag hp_fp16_$sz 2>&1 | grep -a "frames\|Error"
  done
done
echo HEAD_PIPELINE_DONE
