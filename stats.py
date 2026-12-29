"""stats.py RUN_A [RUN_B ...] : bootstrap 95% ranges for the objective (voted and greedy), and paired differences against the first run. Resamples puzzles within each type."""
import sys, json, csv, random, collections; sys.path.insert(0, "../starter_kit/small_brain_big_reasoning_starter_kit"); sys.dont_write_bytecode = True
from evaluate import extract_answer, normalize_answer
import os; av = sys.argv[1:]; data = "data/eval.jsonl"
if "--data" in av: i = av.index("--data"); data = av[i+1]; del av[i:i+2]
E = [json.loads(l) for l in open(data)]; ok = lambda e, x: normalize_answer(x or "", e["answer_type"]) == normalize_answer(e["answer"], e["answer_type"]) != ""
W = dict(seen=.3, harder=.3, unseen=.4); fam = collections.defaultdict(list); [fam[e["split"], e["family"]].append(i) for i, e in enumerate(E)]
def load(d):
    if os.path.exists(d + "/generations.jsonl"):
        G = {}; [G.setdefault(g["id"], g["text"]) for g in map(json.loads, open(d + "/generations.jsonl"))]; P = dict(csv.reader(open(d + "/predictions.csv")))
        return [ok(e, extract_answer(G.get(e["id"], ""))) for e in E], [ok(e, P.get(e["id"])) for e in E]
    F = {f["id"] for f in map(json.loads, open(d + "/failures.jsonl"))}; return [e["id"] not in F for e in E], None
def obj(v, S):
    s = collections.defaultdict(list); [s[k].append(sum(v[i] for i in I) / len(I)) for (k, _), I in S.items()]; m = {k: sum(x) / len(x) for k, x in s.items()}; o = 1
    for k in W: o *= m[k] ** W[k]
    return o, m
R = {d: load(d) for d in av}; rng = random.Random(0); B = [{k: rng.choices(I, k=len(I)) for k, I in fam.items()} for _ in range(1000)]; q = lambda x: (sorted(x)[25], sorted(x)[974])
for j, nm in ((0, "greedy"), (1, "vote")):
    base = None
    for d, r in R.items():
        if r[j] is None: continue
        o, m = obj(r[j], fam); b = [obj(r[j], S) for S in B]; lo, hi = q([x[0] for x in b]); ul, uh = q([x[1]["unseen"] for x in b]); t = f"{nm:6} {d.split('/')[-1]:10} objective {o:.3f} [{lo:.3f}, {hi:.3f}]  unseen {m['unseen']:.3f} [{ul:.3f}, {uh:.3f}]"
        if base: df = [x[0] - y[0] for x, y in zip(b, base)]; l, h = q(df); t += f"  minus first: {sum(df)/1000:+.3f} [{l:+.3f}, {h:+.3f}]"
        else: base = b
        print(t)
