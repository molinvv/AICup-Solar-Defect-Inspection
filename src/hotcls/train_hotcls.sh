#!/usr/bin/env bash
# Train the YOLO11s-cls hotspot classifier with the settings of the original run (hotcls_v1, 2026-11-13).
# Non-default options, read from the train_args stored in weights/1113_2a2a102_hotcls_v1.pt:
#   epochs 30, batch 64, imgsz 128, optimizer AdamW, lr0 0.001667, warmup_bias_lr 0.0,
#   flipud 0.5, erasing 0.0, seed 0, deterministic; all other options at Ultralytics defaults.
# Run from the repository root after src/hotcls/make_crops.py has written outputs/hotcls_data/.
# Usage: src/hotcls/train_hotcls.sh
set -euo pipefail
yolo classify train model=yolo11s-cls.pt data="$PWD/outputs/hotcls_data" \
    epochs=30 batch=64 imgsz=128 optimizer=AdamW lr0=0.001667 warmup_bias_lr=0.0 \
    flipud=0.5 erasing=0.0 seed=0 deterministic=True device=0 workers=8 \
    project="$PWD/runs" name=hotcls_v1 exist_ok=False
