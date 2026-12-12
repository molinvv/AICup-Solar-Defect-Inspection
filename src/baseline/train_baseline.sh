#!/usr/bin/env bash
# Train YOLO11s-seg for one modality with the settings of the original runs:
#   EO:      imgsz 1280, batch 8   (baseline)
#   IR:      imgsz 640,  batch 16  (baseline)
#   IR1280:  imgsz 1280, batch 4   (retraining experiment; excluded from the final pipeline)
#   50 epochs, seed 0, deterministic; all other options at Ultralytics defaults.
# Run from the repository root after src/baseline/labelme_to_yolo.py has written outputs/yolo/.
# Usage: src/baseline/train_baseline.sh EO|IR|IR1280
#   BATCH_OVERRIDE=4 src/baseline/train_baseline.sh EO   (smaller batch to fit GPU memory; nbs=64 keeps the effective batch)
set -euo pipefail
MOD=${1:?usage: $0 EO|IR|IR1280}
case "$MOD" in
    EO)     DATA=EO; IMGSZ=1280; BATCH=8;  NAME=eo_baseline ;;
    IR)     DATA=IR; IMGSZ=640;  BATCH=16; NAME=ir_baseline ;;
    IR1280) DATA=IR; IMGSZ=1280; BATCH=4;  NAME=ir_1280_b4
            export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ;;
    *) echo "modality must be EO, IR or IR1280" >&2; exit 1 ;;
esac
BATCH=${BATCH_OVERRIDE:-$BATCH}
yolo segment train model=yolo11s-seg.pt data="outputs/yolo/$DATA/data.yaml" \
    epochs=50 imgsz="$IMGSZ" batch="$BATCH" seed=0 deterministic=True workers=8 \
    project="$PWD/runs" name="$NAME" exist_ok=False
