"""votes_cost2.py: cheaper versions of the rule, on the real run's answers (new samples, not used to choose the rule) and on the first replay. Cost in seconds is from measured time per answer on the laptop, scaled to 2,000 puzzles."""
import json, collections, random, pool0 as P; from solve import key, extract_answer, unanimous
R = collections.defaultdict(lambda: collections.defaultdict(list))
for r in map(json.loads, open("runs/votes_full/generations.jsonl")): R[r["id"]][r["model"]].append((extract_answer(r["text"]), r["n_tokens"]))
X = collections.defaultdict(dict)
for r in map(json.loads, open("runs/votes/gen.jsonl")): X[r["set"], r["id"]][r["model"]] = [(extract_answer(t), n) for t, n in r["out"]]
def tally(o, t, c, w):
    s = collections.defaultdict(float)
    for g, v in ((o, 1), (t, 1), (c, w)):
        for x in g:
            if x[0]: s[key(x[0])] += v
    return s
D = {}
for name, (r, E) in P.sets.items():
    T, O = P.load(r); A = {e["id"]: e["answer"] for e in E}; Q = collections.defaultdict(list); [Q[e["split"], e["family"]].append(e["id"]) for e in E]; rnd = random.Random(0); BS = [{k: rnd.choices(v, k=len(v)) for k, v in Q.items()} for _ in range(200)]
    D[name + "-replay"] = {i: (T[i][:3], O[i], X[name, i].get("compare", []), X[name, i].get("tuned", []), X[name, i].get("original", [])) for i in A}, A, Q, BS
    D[name + "-run"] = {i: (R[i]["tuned"][:3], R[i]["original"][:3], R[i]["compare"], R[i]["tuned"][3:], R[i]["original"][3:]) for i in A}, A, Q, BS
for nc, w, nt, no, stop in [(4,2,6,6,.7),(4,2,6,6,.6),(3,2,6,6,.6),(2,2,6,6,.7),(2,2,6,6,.6),(2,2,6,3,.6),(2,2,3,3,.6),(2,3,6,6,.6),(2,2,6,6,.5),(1,3,6,6,.6),(0,1,6,6,.6),(2,2,3,6,.6)]:
    out, cost, avg = [], 0, 0
    for name, (G, A, Q, BS) in D.items():
        m = {}; tk = 0
        for i, (t, o, c, xt, xo) in G.items():
            tk += sum(x[1] for x in t)
            if unanimous(t): m[i] = key(t[0][0]) == key(A[i]); continue
            s = tally(o, t, c[:nc], w); tk += sum(x[1] for x in o + c[:nc])
            if not s or max(s.values()) < stop * sum(s.values()): s = tally(o + xo[:no], t + xt[:nt], c[:nc], w); tk += sum(x[1] for x in xo[:no] + xt[:nt])
            m[i] = bool(s) and max(s, key=s.get) == key(A[i])
        o, s = P.sc(m, Q); avg += o / 4; cost += tk / len(A) / 4; out.append(f"{o:.3f} ({s['seen']:.2f}/{s['harder']:.2f}/{s['unseen']:.2f})")
    print(f"c{nc} w{w} +{nt}t+{no}o stop {stop} | avg {avg:.4f} | {cost:5.0f} tok/puzzle |", " | ".join(out))
print(list(D))
