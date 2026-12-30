"""score_full.py RUN...: predictions of full solver runs on old, fresh and (if given) novel2, against v2.0's real runs. python score_full.py votes_full votes_B"""
import csv, json, collections, random, sys, pool0 as P; from solve_v2 import key, unanimous, vote, decide
from solve import extract_answer
def preds(d): return {r["id"]: r["answer"] for r in csv.DictReader(open(f"runs/{d}/predictions.csv"))}
rnd = random.Random(0); runs = {n: preds(n) for n in sys.argv[1:]}; tot = {}
for name, (r, E) in P.sets.items():
    T, O = P.load(r); A = {e["id"]: e["answer"] for e in E}; Q = collections.defaultdict(list); [Q[e["split"], e["family"]].append(e["id"]) for e in E]; BS = [{k: rnd.choices(v, k=len(v)) for k, v in Q.items()} for _ in range(500)]
    v2 = {i: decide(T[i][:3], O[i]) for i in A}; b0 = None
    for n, p in [("v2.0", v2)] + list(runs.items()):
        miss = [i for i in A if i not in p]; m = {i: key(p.get(i, "")) == key(A[i]) for i in A}; o, s = P.sc(m, Q); b = [P.sc(m, Z)[0] for Z in BS]; b0 = b0 or (o, b); d = sorted(x - y for x, y in zip(b, b0[1]))
        print(f"{name:5} {n:12} known {s['seen']:.3f} harder {s['harder']:.3f} new {s['unseen']:.3f} combined {o:.3f} vs v2.0 {o-b0[0]:+.3f} [{d[12]:+.3f},{d[487]:+.3f}] missing {len(miss)}"); tot[name, n] = o, s
