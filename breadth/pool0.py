"""pool.py: fallback rules on both test sets (old = duo run, fresh = trio run). When the tuned answers disagree: weighted vote, w = weight of an original-model answer relative to a tuned one."""
import json, collections, random, sys
sys.path.insert(0, "../submission"); from solve_v2 import key, extract_answer, unanimous, vote
def load(r):
    T, O = collections.defaultdict(list), collections.defaultdict(list)
    for x in map(json.loads, open(f"runs/{r}/generations.jsonl")): (T if x["model"] == "tuned" else O)[x["id"]].append((extract_answer(x["text"]), x["n_tokens"], ""))
    return T, O
def wv(t, o, w):
    c = collections.defaultdict(float); f = {}
    for x, v in [(x, 1.) for x in t] + [(x, w) for x in o]:
        if x[0]: c[key(x[0])] += v; f.setdefault(key(x[0]), x[0])
    return f[max(c, key=lambda k: c[k])] if c else ""
J = lambda p: [json.loads(l) for l in open(p)]
sets = {"old": ("duo", [e for e in J("data/novel.jsonl") if e["family"] not in ("x_letter_pos", "x_handshakes")] + [e for e in J("data/eval2.jsonl") if e["split"] != "unseen"]), "fresh": ("trio", J("data/fresh.jsonl"))}
def sc(m, Z):
    s = collections.defaultdict(list); [s[k[0]].append(sum(m[i] for i in v) / len(v)) for k, v in Z.items()]; s = {k: sum(v) / len(v) for k, v in s.items()}; return s["seen"]**.3 * s["harder"]**.3 * s["unseen"]**.4, s
