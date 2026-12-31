"""build_c.py -> data/up_c: 'brief' adapter for the ORIGINAL model, trained from scratch. Only its own correct solutions, shortest first; no template data at all.
Also writes the test inputs for the same Kaggle job (questions and saved unfinished texts, no answers). Never contains x_* or y_* designs in training."""
import json, random, collections, glob, os, re, sys; sys.path[:0] = ["../starter_kit/small_brain_big_reasoning_starter_kit", "../submission"]; sys.dont_write_bytecode = True
from build_data import load, nt; from solve_v2 import extract_answer
rng = random.Random(3112); ev = {r["question"] for f in ("eval", "eval2", "novel", "fresh", "novel2") for r in load(f"data/{f}.jsonl")} | {r["question"] for r in load("data/F/val.jsonl")}
S = [r for p in sorted(glob.glob("colab/out/breadth[0-9].jsonl") + glob.glob("colab/out/open2_[0-9].jsonl")) for r in load(p)] + load("data/self_solved.jsonl"); by = collections.defaultdict(dict)
for r in S:
    if r["question"] not in ev: by[r["family"]].setdefault(r["question"], r)
out, stat = [], {}
for f, Q in sorted(by.items()):
    assert f[:2] not in ("x_", "y_"); Q = list(Q.values()); rng.shuffle(Q); small = len({r["answer"].lower() for r in Q}) <= 4; got = []
    for r in Q:
        K = len(r["samples"]); k = sum(s["ok"] for s in r["samples"]); ok = sorted((s for s in r["samples"] if s["ok"] and s["n"] <= 700 and s["text"].count("ANSWER:") == 1 and re.search(r"ANSWER:[^\n]*\s*$", s["text"])), key=lambda s: s["n"])
        if ok and not (small and k < .75 * K): got.append((k / K, r, ok))
    got = sorted(got, key=lambda g: (g[0] > .8, rng.random()))[:2600 if f == "o_glm" else 130]
    for p, r, ok in got:
        for j, s in enumerate(ok[:2 if p < .5 and len(ok) > 2 else 1]): out.append(dict(id=f"{r['id']}-c{j}", family=f, src="self", question=r["question"], solution=s["text"].strip(), answer=r["answer"], answer_type=r.get("answer_type", "")))
    stat[f] = len(got)
rng.shuffle(out); val, tr = out[:300], out[300:]; q = {r["question"] for r in val}; tr = [r for r in tr if r["question"] not in q]; d = "data/up_c"; os.makedirs(d, exist_ok=True)
W = lambda n, R: open(f"{d}/{n}.jsonl", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in R)); W("train", tr); W("val", val)
new = load("data/novel.jsonl") + load("data/novel2.jsonl") + [r for r in load("data/fresh.jsonl") if r["split"] == "unseen"]; seen = {}; [seen.setdefault(r["id"], r) for r in new]
W("test_new", [dict(id=r["id"], question=r["question"]) for r in seen.values()])
A = {r["id"]: r for f in ("novel", "eval2", "fresh") for r in load(f"data/{f}.jsonl")}
cut = [g for g in map(json.loads, open("runs/votes_B/generations.jsonl")) if g["model"] == "original" and g["n_tokens"] >= 1020 and not extract_answer(g["text"])]
W("unfinished", [dict(id=g["id"], sample=g["sample"], question=A[g["id"]]["question"], text=g["text"]) for g in cut])
open(d + "/data_marker.txt", "w").write("C"); json.dump(dict(title="innov-sbbr-c", id="risheendra/innov-sbbr-c", licenses=[dict(name="other")]), open(d + "/dataset-metadata.json", "w"))
tk = sorted(nt(r["solution"]) for r in tr); print(f"train {len(tr)} rows, {len(stat)} types, tokens {sum(tk):,} median {tk[len(tk)//2]} p90 {tk[int(.9*len(tk))]}; new-type test {len(seen)}; unfinished {len(cut)}")
