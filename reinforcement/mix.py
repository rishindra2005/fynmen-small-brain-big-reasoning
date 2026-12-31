"""v4/mix.py [NAME]: replay votes that use the original model AND the second adapter, from saved answers. Few fixed variants, no tuning of weights."""
import sys; NAME_ = sys.argv[1] if len(sys.argv) > 1 else "B55"; sys.argv = ["x"]; sys.path[:0] = ["v4"]
import contextlib, io, collections, random
with contextlib.redirect_stdout(io.StringIO()): from score import *
from solve_v2 import extract_answer; from solve import key
def load(ps):
    D = collections.defaultdict(lambda: collections.defaultdict(list))
    for p in ps:
        for g in sorted(J(p), key=lambda g: g["sample"]):
            if g["id"] in E: D[g["id"]][g["model"]].append((extract_answer(g["text"].rstrip()), g["n_tokens"]))
    return D
V, W = load(["runs/votes_B/generations.jsonl", "logs/held/B/generations.jsonl"]), load([f"v4/out_{NAME_}/generations.jsonl"])
def vote(gs):
    c, f = collections.defaultdict(float), {}
    for g, w in gs:
        for a, _ in g:
            if a: c[key(a)] += w; f.setdefault(key(a), a)
    return (f[max(c, key=c.get)], max(c.values()) / sum(c.values())) if c else ("", 0)
def make(rule):
    P, T = {}, 0
    for i in E:
        v, w = V[i], W[i]; t = v["tuned"][:3]
        if len({key(a) for a, _ in t}) == 1 and t[0][0]: P[i] = t[0][0]; T += sum(k for _, k in t); continue
        gs = [(t, 1)] + rule(v, w); a, share = vote(gs)
        P[i] = a; T += sum(k for g, _ in gs for _, k in g)
    return P, T / len(E)
def staged(v, w):   # both models once, extras only if still unsure (same total of extras as v3.0)
    g = [(v["original"][:3], 1), (w["second"][:3], 1), (v["compare"][:2], 2), (w["compare"][:2], 2)]
    return g if vote([(v["tuned"][:3], 1)] + g)[1] >= .6 else g + [(v["original"][3:6], 1), (w["second"][3:6], 1)]
R = {"v3.0 replay": lambda v, w: [(v["original"], 1), (v["compare"], 2), (v["tuned"][3:], 1)], f"{NAME_} replay": lambda v, w: [(w["second"], 1), (w["compare"], 2), (w["tuned"][3:], 1)],
     "both, 3+3, compares 2+2": lambda v, w: [(v["original"][:3], 1), (w["second"][:3], 1), (v["compare"][:2], 2), (w["compare"][:2], 2)],
     "both, 3+3, GRPO compares": lambda v, w: [(v["original"][:3], 1), (w["second"][:3], 1), (w["compare"][:2], 2)], "both, 3+3, orig compares": lambda v, w: [(v["original"][:3], 1), (w["second"][:3], 1), (v["compare"][:2], 2)],
     "both, staged extras": staged, "everything": lambda v, w: [(v["original"], 1), (w["second"], 1), (v["compare"], 2), (w["compare"], 2), (v["tuned"][3:], 1)]}
base = X["v3.0"]; print(f"{'':26}{'known':>7}{'harder':>8}{'new x_':>8}{'new y_':>8}{'metric':>8}  change [95%]            tokens")
for name, f in R.items():
    P_, t = make(f); x = ok(P_); d = sorted(met2(x, S) - met2(base, S) for S in B); print(f"{name:26}" + "".join(f"{m(x, G[g]):8.3f}" for g in list(G)[:4]) + f"{met2(x, G):8.3f}  {met2(x, G) - met2(base, G):+.3f} [{d[25]:+.3f}, {d[974]:+.3f}]  {t:6.0f}")
