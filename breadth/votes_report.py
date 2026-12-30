"""votes_report.py: do more answers help when the tuned answers disagree? t/o = tuned/original answers used, c = answers given after seeing the candidates. 'fresh' and 'old' are separate test sets."""
import json, collections, random, pool0 as P; from solve_v2 import key, extract_answer, unanimous, vote
X = collections.defaultdict(dict)
for r in map(json.loads, open("runs/votes/gen.jsonl")): X[r["set"], r["id"]][r["model"]] = [(extract_answer(t), n, "") for t, n in r["out"]]
have = {m for v in X.values() for m in v}; print("have", have)
def rule(t, o, c, nt, no, nc, w=1):
    s = collections.defaultdict(float); f = {}
    for x, v in [(x, 1) for x in o[:no]] + [(x, 1) for x in t[:nt]] + [(x, w) for x in c[:nc]]:
        if x[0]: s[key(x[0])] += v; f.setdefault(key(x[0]), x[0])
    return f[max(s, key=s.get)] if s else ""
R = {"now 3t+3o": (3, 3, 0), "5t+5o": (5, 5, 0), "9t+9o": (9, 9, 0), "9t+3o": (9, 3, 0), "3t+9o": (3, 9, 0), "3t+3o+4c": (3, 3, 4), "9t+9o+4c": (9, 9, 4), "9t+9o+4c x2": (9, 9, 4, 2), "4c only": (0, 0, 4)}
tot = {}
for name, (r, E) in P.sets.items():
    T, O = P.load(r); A = {e["id"]: e["answer"] for e in E}; Q = collections.defaultdict(list); [Q[e["split"], e["family"]].append(e["id"]) for e in E]; rnd = random.Random(0); BS = [{k: rnd.choices(v, k=len(v)) for k, v in Q.items()} for _ in range(300)]; b0 = None
    for n, a in R.items():
        if (a[2] and "compare" not in have) or (a[1] > 3 and "original" not in have): continue
        m = {}
        for i in A:
            t = T[i][:3]; x = X.get((name, i), {}); m[i] = key(t[0][0] if unanimous(t) else rule(t + x.get("tuned", []), O[i] + x.get("original", []), x.get("compare", []), *a)) == key(A[i])
        o, s = P.sc(m, Q); b = [P.sc(m, Z)[0] for Z in BS]; b0 = b0 or (o, b); d = sorted(p - q for p, q in zip(b, b0[1])); print(f"{name:5} {n:14} known {s['seen']:.3f} harder {s['harder']:.3f} new {s['unseen']:.3f} combined {o:.3f} {o-b0[0]:+.3f} [{d[7]:+.3f},{d[292]:+.3f}]")
