"""b_vs_f.py: new adapter B against F, both with the new voting, paired bootstrap. F's old/fresh run used more votes per puzzle than B's."""
import csv, json, random, collections, pool0 as P; from solve import key
pr = lambda d: {r["id"]: r["answer"] for r in csv.DictReader(open(f"{d}/predictions.csv"))}
rnd = random.Random(1); F, B = pr("runs/votes_full"), pr("runs/votes_B"); E = P.sets["old"][1] + P.sets["fresh"][1]; Q = collections.defaultdict(list); A = {e["id"]: e["answer"] for e in E}; [Q[e["split"], e["family"]].append(e["id"]) for e in E]
f, b = ({i: key(p[i]) == key(A[i]) for i in A} for p in (F, B)); d = []
for _ in range(1000): Z = {k: rnd.choices(v, k=len(v)) for k, v in Q.items()}; x, y = P.sc(b, Z), P.sc(f, Z); d.append((x[0] - y[0], *[x[1][k] - y[1][k] for k in ("seen", "harder", "unseen")]))
x, y = P.sc(b, Q), P.sc(f, Q); print("old+fresh together: B", x, "F", y)
for j, n in enumerate(("combined", "known", "harder", "new")): s = sorted(v[j] for v in d); print(n, f"[{s[25]:+.3f}, {s[974]:+.3f}]")
N = [json.loads(l) for l in open("data/novel2.jsonl")]; F, B = pr("logs/held/F"), pr("logs/held/B"); f = [key(F[e["id"]]) == key(e["answer"]) for e in N]; b = [key(B[e["id"]]) == key(e["answer"]) for e in N]
print("held-out: only B right", sum(y and not x for x, y in zip(f, b)), "only F right", sum(x and not y for x, y in zip(f, b)))
