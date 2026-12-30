"""novel_check.py: the 360 held-out puzzles (12 types written after all tuning, used once). v2.0 = first 3 tuned + first 3 original answers of the same run."""
import csv, json, collections, random, sys; sys.path.insert(0, "../submission"); from solve import key, extract_answer; from solve_v2 import decide
E = [json.loads(l) for l in open("data/novel2.jsonl")]; A = {e["id"]: e["answer"] for e in E}; Q = collections.defaultdict(list); [Q[e["family"]].append(e["id"]) for e in E]
def L(d):
    R = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in map(json.loads, open(f"{d}/generations.jsonl")): R[r["id"]][r["model"]].append((extract_answer(r["text"]), r["n_tokens"], ""))
    return R, {r["id"]: r["answer"] for r in csv.DictReader(open(f"{d}/predictions.csv"))}
F, pF = L(sys.argv[1]); B, pB = L(sys.argv[2])
C = {"v2.0": {i: decide(F[i]["tuned"][:3], F[i]["original"][:3]) for i in A}, "F + new voting": pF, "B + v2.0 voting": {i: decide(B[i]["tuned"][:3], B[i]["original"][:3]) for i in A}, "B + new voting": pB}
rnd = random.Random(0); BS = [{k: rnd.choices(v, k=len(v)) for k, v in Q.items()} for _ in range(1000)]; b0 = None
for n, p in C.items():
    m = {i: key(p[i]) == key(A[i]) for i in A}; f = lambda Z: sum(m[i] for v in Z.values() for i in v) / len(A); b = [f(Z) for Z in BS]; b0 = b0 or (f(Q), b); d = sorted(x - y for x, y in zip(b, b0[1])); print(f"{n:16} {f(Q):.3f} {f(Q)-b0[0]:+.3f} [{d[25]:+.3f},{d[974]:+.3f}]  " + " ".join(f"{k[2:]} {sum(m[i] for i in v)}" for k, v in Q.items()))
