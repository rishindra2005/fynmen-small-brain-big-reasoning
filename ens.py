"""ens.py: could answers from the original model rescue F on new types? Replay. Known types only have the original's single greedy answer (Kaggle run)."""
import json, csv, collections
from solve import key, extract_answer
E = [e for e in map(json.loads, open("data/novel.jsonl")) if e["family"] not in ("x_letter_pos", "x_handshakes")] + [e for e in map(json.loads, open("data/eval2.jsonl")) if e["split"] != "unseen"]
def load(*rs):
    G = collections.defaultdict(list)
    for r in rs:
        for x in map(json.loads, open(f"runs/{r}/generations.jsonl")): G[x["id"]].append(extract_answer(x["text"]))
    return G
F, B = load("nov-f100", "f100-eval2-local"), load("nov-base"); bp = dict(csv.reader(open("logs/a2-joint/runs/base/predictions.csv")))
for e in E: B[e["id"]] = B[e["id"]] or [bp[e["id"]]]
def vote(g): c = collections.Counter(key(a) for a in g if a); return "" if not c else next(a for a in g if a and c[key(a)] == max(c.values()))
un = lambda i: len({key(a) for a in F[i][:3]}) == 1 and F[i][0]
S = {"F voted": lambda i: vote(F[i]), "original 1": lambda i: B[i][0], "F if unanimous, else original": lambda i: F[i][0] if un(i) else (B[i][0] or vote(F[i])), "3 F + 1 original": lambda i: vote(F[i][:3] + B[i][:1]), "all F + 1 original": lambda i: vote(F[i] + B[i][:1])}
for n, f in S.items():
    d = collections.defaultdict(list); [d[e["split"], e["family"]].append(key(f(e["id"])) == key(e["answer"])) for e in E]; s = collections.defaultdict(list); [s[k[0]].append(sum(v)/len(v)) for k, v in d.items()]; s = {k: sum(v)/len(v) for k, v in s.items()}
    print(f"{n:32}", {k: round(v, 3) for k, v in s.items()}, "combined", round(s["seen"]**.3*s["harder"]**.3*s["unseen"]**.4, 3))
for sp in ("seen", "harder", "unseen"):
    I = [e for e in E if e["split"] == sp]; u = [e for e in I if un(e["id"])]; print(sp, "F unanimous", len(u), "of", len(I), "right when unanimous", round(sum(key(F[e["id"]][0]) == key(e["answer"]) for e in u)/len(u), 2))
