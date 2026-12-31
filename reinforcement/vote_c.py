"""vote_c.py: what if the brief SFT adapter took the original model's place in the vote? Replay on the 837 old+fresh new-type puzzles, saved answers only. Equal numbers of answers in each comparison."""
import collections, itertools, json, random, sys; sys.path[:0] = [".", "../submission"]; from solve_v2 import key, extract_answer
J = lambda p: [json.loads(l) for l in open(p)]; A = {e["id"]: e for f in ("novel", "fresh") for e in J(f"data/{f}.jsonl") if f == "novel" or e["split"] == "unseen"}
def load(p, m=None):
    D = collections.defaultdict(list)
    for g in J(p):
        if g["id"] in A and (m is None or g["model"] == m): D[g["id"]].append(key(extract_answer(g["text"]) or ""))
    return D
T, Ov, Cv = (load("runs/votes_B/generations.jsonl", m) for m in ("tuned", "original", "compare")); C, O = load("logs/c-brief/brief.jsonl"), load("logs/c-brief/original.jsonl"); ids = [i for i in A if i in T and i in C and i in O]
F = collections.defaultdict(list); [F[A[i]["family"]].append(i) for i in ids]; K = {i: key(A[i]["answer"]) for i in ids}
def vote(*groups):   # (answers, weight), first group wins ties
    c = collections.defaultdict(float)
    for n, (g, w) in enumerate(groups):
        for x in g:
            if x: c[x] += w + 1e-6 * (len(groups) - n)
    return max(c, key=c.get) if c else ""
una = lambda g: len(set(g)) == 1 and bool(g[0])
R = {"tuned B x3": lambda i: vote((T[i][:3], 1)), "original x3": lambda i: vote((O[i], 1)), "SFT x3": lambda i: vote((C[i], 1)),
     "B3 agree, else +orig3": lambda i: T[i][0] if una(T[i][:3]) else vote((O[i], 1), (T[i][:3], 1)), "B3 agree, else +SFT3": lambda i: T[i][0] if una(T[i][:3]) else vote((C[i], 1), (T[i][:3], 1)),
     "B3 agree, else +SFT3+orig3": lambda i: T[i][0] if una(T[i][:3]) else vote((C[i], 1), (O[i], 1), (T[i][:3], 1)), "SFT3 agree, else +B3": lambda i: C[i][0] if una(C[i]) else vote((C[i], 1), (T[i][:3], 1)),
     "SFT3 agree, else +orig3": lambda i: C[i][0] if una(C[i]) else vote((C[i], 1), (O[i], 1)), "SFT3 agree, else +B3+orig3": lambda i: C[i][0] if una(C[i]) else vote((C[i], 1), (O[i], 1), (T[i][:3], 1)),
     "SFT3+B3 all six vote": lambda i: vote((C[i], 1), (T[i][:3], 1)), "all nine vote": lambda i: vote((C[i], 1), (O[i], 1), (T[i][:3], 1)),
     "v3.0 answers as run (saved)": None, "v3.0 votes + SFT3": lambda i: T[i][0] if una(T[i][:3]) else vote((Ov[i], 1), (C[i], 1), (Cv[i], 2), (T[i], 1))}
import csv; P = {r["id"]: key(r["answer"]) for r in csv.DictReader(open("runs/votes_B/predictions.csv"))}; R["v3.0 answers as run (saved)"] = lambda i: P.get(i, "")
ok = {n: {i: r(i) == K[i] for i in ids} for n, r in R.items()}; mac = lambda n, f: sum(sum(ok[n][i] for i in v) / len(v) for v in f) / len(f); rnd = random.Random(0); BS = [[rnd.choices(v, k=len(v)) for v in F.values()] for _ in range(400)]; ref = "v3.0 answers as run (saved)"; rb = [mac(ref, z) for z in BS]
print(len(ids), "puzzles,", len(F), "types; mean over types, change against v3.0 as run")
for n in R: d = sorted(mac(n, z) - b for z, b in zip(BS, rb)); print(f"{n:30} {mac(n, list(F.values())):.3f}  {mac(n, list(F.values())) - mac(ref, list(F.values())):+.3f} [{d[10]:+.3f}, {d[389]:+.3f}]")
orc = lambda *G: sum(sum(any(K[i] in g[i] for g in G) for i in v) / len(v) for v in F.values()) / len(F); T3 = {i: T[i][:3] for i in ids}; print(f"some answer is right: B3 {orc(T3):.3f}, B3+orig3 {orc(T3, O):.3f}, B3+SFT3 {orc(T3, C):.3f}, all {orc(T3, O, C):.3f}")
