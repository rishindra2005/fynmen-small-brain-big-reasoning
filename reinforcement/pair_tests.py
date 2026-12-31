"""pair_tests.py NAME=FILE ...: same test puzzles, one answer each; paired differences against the first file, bootstrap over puzzles, plus a sign test."""
import json, random, sys, collections, math; sys.path[:0] = ["../starter_kit/small_brain_big_reasoning_starter_kit", "grpo"]; import grpo
V = {r["id"]: r for r in map(json.loads, open("data/g1/test.jsonl"))}; A = {i: (r["answer"], r.get("answer_type") or "string") for i, r in V.items()}; X = {}
for a in sys.argv[1:]: n, p = a.split("=", 1); X[n] = {r["id"]: (r["ok"], r["answered"], len(r["tokens"])) for r in grpo.score([json.loads(l) for l in open(p)], A)}
ref = next(iter(X)); rnd = random.Random(0)
for n, x in X.items():
    print(f"{n:22}", " ".join(f"{s} {sum(x[i][0] for i in I)/len(I):.3f}" for s in ("new", "known") for I in [[i for i in x if V[i]["split"] == s]]), f"finished {sum(v[1] for v in x.values())/len(x):.3f} tokens {sum(v[2] for v in x.values())/len(x):.0f}")
    if n != ref:
        r = X[ref]; w = sum(x[i][0] and not r[i][0] for i in x); l = sum(r[i][0] and not x[i][0] for i in x); m = w + l; p = min(1, 2 * sum(math.comb(m, k) for k in range(min(w, l) + 1)) / 2 ** m) if m else 1; I = list(x); D = sorted(sum(x[i][0] - r[i][0] for i in rnd.choices(I, k=len(I))) / len(I) for _ in range(2000)); print(f"{'':22} against {ref}: {w} gained, {l} lost, change {(w-l)/len(x):+.3f} [{D[50]:+.3f}, {D[1949]:+.3f}], sign test p={p:.2f}")
