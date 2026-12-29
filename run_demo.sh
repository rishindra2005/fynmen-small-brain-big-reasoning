#!/usr/bin/env bash
# Solve the example puzzles and compare with the known answers. Extra arguments go to solve.py (T4: --dtype float16).
set -euo pipefail; cd "$(dirname "$0")"; export PATH="$PWD/.venv/bin:$PATH"   # vLLM looks for ninja on PATH
python solve.py --input examples/puzzles.jsonl --output-dir out/demo --weights-dir weights/ "$@"
python - <<'P'
import csv, json; from solve import key
P = dict(csv.reader(open("out/demo/predictions.csv"))); A = [json.loads(l) for l in open("examples/answers.jsonl")]; n = 0
for a in A: ok = key(P[a["id"]]) == key(a["answer"]); n += ok; print("ok   " if ok else "WRONG", a["family"].ljust(20), "model:", P[a["id"]].ljust(18), "answer:", a["answer"])
print(f"{n}/{len(A)} correct")
P
