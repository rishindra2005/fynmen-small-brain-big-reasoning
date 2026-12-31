"""v4/score.py NAME...: v4 candidates against v3.0 on fresh + novel2, paired, by the rule in EXPERIMENTS.md."""
import collections, csv, json, os, random, sys; sys.path[:0] = [".", "../submission", "../starter_kit/small_brain_big_reasoning_starter_kit"]; from evaluate import normalize_answer as N
J = lambda p: [json.loads(l) for l in open(p)]; P = lambda p: {r["id"]: r["answer"] for r in csv.DictReader(open(p))}
E = {}; [E.update({r["id"]: dict(r, set=s)}) for s in ("fresh", "novel2") for r in J(f"data/{s}.jsonl")]; b = {**P("runs/votes_B/predictions.csv"), **P("logs/held/B/predictions.csv")}
ok = lambda p: {i: bool(p.get(i)) and N(p[i], e.get("answer_type") or "string") == N(e["answer"], e.get("answer_type") or "string") for i, e in E.items()}
X = {"v3.0": ok(b)}; [X.update({n: ok(P(f"v4/out_{n}/predictions.csv"))}) for n in sys.argv[1:]]; G = {"fresh known": [i for i, e in E.items() if e["set"] == "fresh" and e["split"] == "seen"], "fresh harder": [i for i, e in E.items() if e["split"] == "harder"], "fresh new (x_)": [i for i, e in E.items() if e["set"] == "fresh" and e["split"] == "unseen"], "novel2 new (y_)": [i for i, e in E.items() if e["set"] == "novel2"]}; G["all new"] = G["fresh new (x_)"] + G["novel2 new (y_)"]
m = lambda x, I: sum(x[i] for i in I) / len(I); met = lambda x, S: m(x, S["fresh known"]) ** .3 * m(x, S["fresh harder"]) ** .3 * m(x, S["fresh new (x_)"]) ** .4; met2 = lambda x, S: m(x, S["fresh known"]) ** .3 * m(x, S["fresh harder"]) ** .3 * m(x, S["all new"]) ** .4
def boot(S, r):
    Z = {}
    for g in list(S)[:4]:
        f = collections.defaultdict(list); [f[E[i]["family"]].append(i) for i in S[g]]; Z[g] = [i for v in f.values() for i in r.choices(v, k=len(v))]
    Z["all new"] = Z["fresh new (x_)"] + Z["novel2 new (y_)"]; return Z
r = random.Random(0); B = [boot(G, r) for _ in range(1000)]
for n, x in X.items():
    for g, f in [(g, (lambda x, S, g=g: m(x, S[g]))) for g in G] + [("metric, fresh", met), ("metric, both", met2)]:
        d = sorted(f(x, S) - f(X["v3.0"], S) for S in B) if n != "v3.0" else [0] * 1000; I = G.get(g, []); print(f"{n:5} {g:16} {f(x, G):.3f}  {f(x, G) - f(X['v3.0'], G):+.3f} [{d[25]:+.3f}, {d[974]:+.3f}]" + (f"  {sum(x[i] and not X['v3.0'][i] for i in I)} gained {sum(X['v3.0'][i] and not x[i] for i in I)} lost" if I else ""))
    p = f"v4/out_{n}/run_info.json"
    if os.path.exists(p): j = json.load(open(p)); print(f"{n:5} tokens per puzzle {j['mean_generated_tokens']:.0f}, parameters {j['n_params']:,}, {j['wall_seconds']:.0f} s (first answers reused)")
