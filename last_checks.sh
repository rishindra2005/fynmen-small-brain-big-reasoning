#!/bin/bash
# midpoint between F and the targeted run (<=5 votes), then F100 with up to 9 votes. Same inputs as f100-eval2-local.
set -u; cd "$(dirname "$0")"; source ../bakeoff/scripts/env.sh; export HF_HUB_OFFLINE=1; PY=../bakeoff/.srv/bin/python
$PY merge.py --adapter logs/f-joint/run/adapter:0.5 runs/t2/adapter:0.5 --out weights/mid/base 2>&1 | grep -E "params|rror" 
run() { mkdir -p runs/$1; cp runs/f100-eval2-local/inputs.jsonl runs/$1/; $PY -Bu solve.py --input runs/$1/inputs.jsonl --output-dir runs/$1 --weights-dir $2 --first 3 --most $3 --max-seqs 96 --mem 0.82 > runs/$1/solve.log 2>&1; echo "== $1 exit $? $(date +%H:%M)"; $PY score.py runs/$1 --data data/eval2.jsonl; }
run mid-eval2 weights/mid 5; run f100-most9-eval2 ../freeze/f100 9
