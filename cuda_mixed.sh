#!/bin/bash
set -eu
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TZ=Asia/Kolkata
exec >> logs/cuda-mixed.log 2>&1
date
while (( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits |head -1) < 6800 )); do
    [[ $(date +%Y%m%d%H%M) < 202612292045 ]] || exit 1
    sleep 15
done
[[ ! -d runs/cuda-mixed ]] || exit 1
date
../bakeoff/.srv/bin/python -Bu train_tpu.py --device cuda --model ../bakeoff/models/qwen35 --steps 1024 --batch 2 --lr 1e-5 --val-batches 32 --val-every 128 --save-every 128 --train data/up_g/train.jsonl --val data/up_g/val.jsonl --init-adapter logs/f-joint/run/adapter --out runs/cuda-mixed --time-limit .6
