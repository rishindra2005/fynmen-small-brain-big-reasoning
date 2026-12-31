"""build_dpo.py -> data/up_d/{pairs,val_pairs}.jsonl: right against wrong answers of the ORIGINAL model to the same puzzle. chosen = shortest right answer.
rejected = a finished wrong answer where there is one, else an answer that ran out of space (at most 40% of the pairs, or the model would only learn 'be short')."""
import json, random, collections, glob, os, re, sys; sys.path[:0] = ["../starter_kit/small_brain_big_reasoning_starter_kit"]; sys.dont_write_bytecode = True
from build_data import load, nt
rng = random.Random(3112); ev = {r["question"] for f in ("eval", "eval2", "novel", "fresh", "novel2") for r in load(f"data/{f}.jsonl")} | {r["question"] for r in load("data/F/val.jsonl") + load("data/up_c/val.jsonl")}
W, U, seen = collections.defaultdict(list), collections.defaultdict(list), set()
for p in sorted(glob.glob("colab/out/breadth[0-9].jsonl") + glob.glob("colab/out/open2_[0-9].jsonl")) + ["data/self_solved.jsonl"]:
    cap = 600 if "self_solved" in p else 900; R = load(p)
    for r in R:
        assert r["family"][:2] not in ("x_", "y_"); S = r["samples"]
        if r["question"] in ev or r["question"] in seen: continue
        seen.add(r["question"]); ok = sorted((s for s in S if s["ok"] and s["n"] <= 700 and s["text"].count("ANSWER:") == 1 and re.search(r"ANSWER:[^\n]*\s*$", s["text"])), key=lambda s: s["n"])
        if not ok or sum(s["ok"] for s in S) / len(S) < .25: continue
        bad = [s for s in S if not s["ok"]]; fin = [s for s in bad if s["n"] < cap and s["text"].count("ANSWER:") == 1 and re.search(r"ANSWER:[^\n]*\S\s*$", s["text"])]; cut = [s for s in bad if s["n"] >= cap and "ANSWER:" not in s["text"]]
        b = min(fin, key=lambda s: abs(s["n"] - ok[0]["n"])) if fin else rng.choice(cut) if cut else None   # wrong answer of similar length: teaches right against wrong, not short against long
        if b: (W if fin else U)[r["family"]].append(dict(id=r["id"], family=r["family"], question=r["question"], chosen=ok[0]["text"].strip(), rejected=b["text"].strip(), rejected_finished=bool(fin)))
def spread(D, n):   # take evenly from every type
    Q = [rng.sample(v, len(v)) for _, v in sorted(D.items())]; o = []
    while len(o) < n and any(Q):
        for q in Q:
            if q and len(o) < n: o.append(q.pop())
    return o
w = spread(W, 2100); u = spread(U, min(1400, len(w) * 2 // 3)); P = w + u; rng.shuffle(P); val, tr = P[:120], P[120:]; d = "data/up_d"; os.makedirs(d, exist_ok=True)
for n, R in (("pairs", tr), ("val_pairs", val)): open(f"{d}/{n}.jsonl", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in R))
open(d + "/dpo_marker.txt", "w").write("D"); json.dump(dict(title="innov-sbbr-d", id="risheendra/innov-sbbr-d", licenses=[dict(name="other")]), open(d + "/dataset-metadata.json", "w"))
m = lambda k, R: sum(nt(r[k]) for r in R) / max(1, len(R)); print(f"available: finished-wrong {sum(map(len, W.values()))}, cut-off {sum(map(len, U.values()))}. used {len(tr)} train + {len(val)} val, types {len({r['family'] for r in P})}")
print(f"mean tokens: finished pairs {m('chosen', w):.0f} right / {m('rejected', w):.0f} wrong; cut-off pairs {m('chosen', u):.0f} / {m('rejected', u):.0f}"); print(collections.Counter(r["family"] for r in P).most_common(8))
