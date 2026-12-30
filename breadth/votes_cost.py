"""votes_cost.py: gain against extra generations. Stop rule: after 3t+3o+c compare answers, add the extra tuned/original answers only if the leader holds less than `stop` of the weight."""
import json, collections, random, pool0 as P; from solve import key, extract_answer, unanimous
X = collections.defaultdict(dict)
for r in map(json.loads, open("runs/votes/gen.jsonl")): X[r["set"], r["id"]][r["model"]] = [(extract_answer(t), n, "") for t, n in r["out"]]
def tally(t, o, c, w):
    s = collections.defaultdict(float)
    for x, v in [(x, 1) for x in o] + [(x, 1) for x in t] + [(x, w) for x in c]:
        if x[0]: s[key(x[0])] += v
    return s
def ans(t, o, c, xt, xo, nc, w, stop):
    s = tally(t, o, c[:nc], w); T = sum(s.values()) or 1; n = 3 + nc
    if (xt or xo) and max(s.values(), default=0) / T < stop: s = tally(t + xt, o + xo, c[:nc], w); n += len(xt) + len(xo)
    return (max(s, key=s.get) if s else ""), n
D = {}
for name, (r, E) in P.sets.items():
    T, O = P.load(r); A = {e["id"]: e["answer"] for e in E}; Q = collections.defaultdict(list); [Q[e["split"], e["family"]].append(e["id"]) for e in E]; rnd = random.Random(0); D[name] = T, O, A, Q, [{k: rnd.choices(v, k=len(v)) for k, v in Q.items()} for _ in range(300)]
base = {}
for nc, w, nt, no, stop in [(0,1,0,0,0),(4,1,0,0,0),(4,2,0,0,0),(4,1,0,2,2),(4,1,0,6,2),(4,2,0,6,2),(4,1,2,2,2),(4,2,2,2,2),(4,2,4,4,2),(4,2,6,6,2),(4,2,6,6,.7),(4,2,6,6,.6),(4,2,6,6,.5),(4,2,4,4,.6),(2,2,0,0,0),(2,2,6,6,.6)]:
    L = f"c{nc} w{w} +{nt}t+{no}o stop {stop}"; out = []
    for name, (T, O, A, Q, BS) in D.items():
        m, g = {}, 0
        for i in A:
            t = T[i][:3]
            if unanimous(t): m[i] = key(t[0][0]) == key(A[i]); g += 3; continue
            x = X[name, i]; p, n = ans(t, O[i], x["compare"], x["tuned"][:nt], x["original"][:no], nc, w, stop); m[i] = p == key(A[i]); g += 3 + n
        o, s = P.sc(m, Q); b = [P.sc(m, Z)[0] for Z in BS]; base.setdefault(name, (o, b)); d = sorted(p - q for p, q in zip(b, base[name][1])); out.append(f"{o:.3f} ({s['seen']:.2f}/{s['harder']:.2f}/{s['unseen']:.2f}) [{d[7]:+.3f},{d[292]:+.3f}] {g/len(A):4.1f} gens")
    print(f"{L:24}", " | ".join(out))
