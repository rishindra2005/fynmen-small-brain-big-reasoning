"""novel_report.py RUN...: greedy and voted accuracy per never-trained type, with paired bootstrap against the first run."""
import json, csv, sys, random, collections
from solve import key, extract_answer
E = [json.loads(l) for l in open("data/novel.jsonl")]; F = collections.defaultdict(list); [F[e["family"]].append(e) for e in E]; NEAR = ("x_letter_pos", "x_handshakes"); NEW = [f for f in F if f not in NEAR]; M = {}
for r in sys.argv[1:]:
    g = {}; t = collections.Counter()
    for x in map(json.loads, open(f"runs/nov-{r}/generations.jsonl")): g.setdefault(x["id"], x); t["tok"] += x["n_tokens"]
    P = dict(csv.reader(open(f"runs/nov-{r}/predictions.csv"))); ok = lambda e, a: key(a) == key(e["answer"])
    M[r] = {m: {e["id"]: ok(e, a(e["id"])) for e in E} for m, a in (("greedy", lambda i: extract_answer(g[i]["text"])), ("vote", lambda i: P[i]))}
    print(r.ljust(6), "cut off at the limit:", sum(g[e["id"]]["n_tokens"] >= 1024 for e in E), " greedy tokens:", round(sum(g[e["id"]]["n_tokens"] for e in E) / len(E)))
for m in ("greedy", "vote"):
    print(f"\n{m}".ljust(16), *[r.rjust(6) for r in M])
    for f in F: print(f.ljust(15), *[str(sum(M[r][m][e["id"]] for e in F[f])).rjust(6) for r in M], "/40", "(near a trained type)" if f in NEAR else "")
    mean = lambda r, S: sum(sum(M[r][m][i] for i in S[f]) / len(S[f]) for f in NEW) / len(NEW); I = {f: [e["id"] for e in F[f]] for f in NEW}; b = list(M)[0]; R = random.Random(0)
    print("mean of 10 new ", *[f"{mean(r, I):.3f}".rjust(6) for r in M]); B = [{f: R.choices(I[f], k=len(I[f])) for f in NEW} for _ in range(1000)]
    for r in list(M)[1:]: d = sorted(mean(r, S) - mean(b, S) for S in B); print(f"  {r} minus {b}: {mean(r, I) - mean(b, I):+.3f} [{d[25]:+.3f}, {d[974]:+.3f}]")
