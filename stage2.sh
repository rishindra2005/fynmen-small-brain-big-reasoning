#!/bin/bash
# stage 2: targeted curriculum from the F adapter on one 8 GB GPU, then export and score. Never touches freeze/.
set -u; cd "$(dirname "$0")"; source ../bakeoff/scripts/env.sh; export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=../bakeoff/.srv/bin/python
[ -e runs/t2 ] && { echo "runs/t2 exists"; exit 1; }
$PY -Bu train_local.py --device cuda --model ../bakeoff/models/qwen35 --steps 350 --accum 12 --batch 1 --lr 1e-4 --last-layers 24 --length 768 --targets 256 --val-batches 100 --val-every 117 --save-every 117 --train data/up_t/train.jsonl --val data/up_g/val.jsonl --init-adapter logs/f-joint/run/adapter --out runs/t2 --time-limit 0.85 > logs/t2.log 2>&1 || { tail -5 logs/t2.log; exit 1; }
grep -h '"loss"' runs/t2/logs/val.jsonl
ev() { # label adapter data
  [ -e weights/$1 ] || $PY merge.py --adapter $2 --out weights/$1/base 2>&1 | grep params; o=runs/$1-$3; mkdir -p $o
  $PY -c "import json;[print(json.dumps({'id':r['id'],'question':r['question']},ensure_ascii=False)) for r in map(json.loads,open('data/$3.jsonl'))]" > $o/inputs.jsonl 2>/dev/null
  $PY -Bu solve.py --input $o/inputs.jsonl --output-dir $o --weights-dir weights/$1 --first 3 --most 5 --max-seqs 96 --mem 0.82 > $o/solve.log 2>&1; echo "== $1 $3 exit $?"; $PY score.py $o --data data/$3.jsonl 2>/dev/null
}
date; ev t2 runs/t2/adapter eval2; date
