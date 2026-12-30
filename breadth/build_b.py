"""build_b.py -> data/up_b: the 'breadth' training round. Mostly many puzzle types solved by the ORIGINAL model in its own words (checked answers), plus a rebalanced part of the explicit family data.
Never contains the x_* or y_* test designs nor any evaluation question."""
import json, random, collections, glob, os, re, sys; sys.path.insert(0, "../starter_kit/small_brain_big_reasoning_starter_kit"); sys.dont_write_bytecode = True
from evaluate import extract_answer, normalize_answer; from build_data import load, nt
rng = random.Random(1230); ev = {r["question"] for f in ("eval", "eval2", "novel", "fresh", "novel2") for r in load(f"data/{f}.jsonl")} | {r["question"] for r in load("data/F/val.jsonl")}
S = [r for p in sorted(glob.glob("colab/out/breadth[0-9].jsonl") + glob.glob("colab/out/open2_[0-9].jsonl")) for r in load(p)]; n_new = len(S); S += load("data/self_solved.jsonl")
by = collections.defaultdict(dict)
for r in S:
    if r["question"] not in ev: by[r["family"]].setdefault(r["question"], r)
CAP = {"o_glm": 2200}; out, stat = [], {}
for f, Q in sorted(by.items()):
    Q = list(Q.values()); rng.shuffle(Q); small = len({r["answer"].lower() for r in Q}) <= 4; got = []   # few possible answers: a right one may be luck, so ask for more agreement
    for r in Q:
        ok = sorted((s for s in r["samples"] if s["ok"] and s["n"] <= 700 and s["text"].count("ANSWER:") == 1 and re.search(r"ANSWER:[^\n]*\s*$", s["text"])), key=lambda s: s["n"]); k = sum(s["ok"] for s in r["samples"]); K = len(r["samples"])
        if not ok or (small and k < .75 * K): continue
        got.append((k / K, r, ok))
    hard = sorted(got, key=lambda g: (g[0] > .8, rng.random()))[:CAP.get(f, 90 if f[0] != "u" else 60)]   # puzzles the model sometimes misses teach the most
    for p, r, ok in hard:
        for j, s in enumerate(ok[:2 if p < .8 else 1]): out.append(dict(id=f"{r['id']}-b{j}", family=f, src="self", question=r["question"], solution=s["text"].strip(), answer=r["answer"], answer_type=r.get("answer_type", "")))
    stat[f] = (len(Q), len(got), len(hard))
nb = len(out)
# rejection sampling: right answers of the stage-1 model on new weak-family puzzles, mostly ones it sometimes misses
rft = [r for r in (load("colab/out/rft.jsonl") if os.path.exists("colab/out/rft.jsonl") else []) if r["question"] not in ev]; rng.shuffle(rft); nr = 0; rc = collections.Counter()
for r in rft:
    k = sum(s["ok"] for s in r["samples"]); ok = sorted({s["text"].strip(): s["n"] for s in r["samples"] if s["ok"]}.items(), key=lambda x: x[1]); w = 2 if k <= 3 else 1
    if not k or (k == len(r["samples"]) and rng.random() > .3): continue
    for j, (t, _) in enumerate(ok[:w]): out.append(dict(id=f"{r['id']}-{j}", family=r["family"], src="rft", question=r["question"], solution=t, answer=r["answer"], answer_type=r["answer_type"])); nr += 1; rc[r["family"]] += 1
print("rejection-sampled rows", nr, dict(rc))
ex = load("data/up_g/train.jsonl"); rng.shuffle(ex); want = dict(coding=600, h_coding=500, scheduling=550, h_scheduling=400, seating=500, h_seating=400, calendar=400, h_calendar=400, series=250, h_series=250, arith=150, h_arith=150, blood=120, h_blood=100, direction=120, h_direction=100); c = collections.Counter()
for r in ex:
    w = want.get(r["family"], 35 if r["family"].startswith("n_") else 0)
    if c[r["family"]] < w and r["question"] not in ev: c[r["family"]] += 1; out.append(r)
rng.shuffle(out); d = "data/up_b"; os.makedirs(d, exist_ok=True); val = load("data/up_g/val.jsonl"); held = {r["question"] for r in val}; out = [r for r in out if r["question"] not in held]
assert not {r["question"] for r in out} & ev
for fn, Y in (("train", out), ("val", val)):
    with open(f"{d}/{fn}.jsonl", "w") as f: [f.write(json.dumps(r, ensure_ascii=False) + "\n") for r in Y]
open(d + "/data_marker.txt", "w").write("B"); json.dump(dict(title="innov-sbbr-b", id="KAGGLE_USER/innov-sbbr-b", licenses=[dict(name="other")]), open(d + "/dataset-metadata.json", "w"))
tk = sorted(nt(r["solution"]) for r in out); print(f"new generated puzzles {n_new}; broad rows {nb}, explicit family rows {sum(c.values())}, total {len(out)}, target tokens {sum(tk):,}, median {tk[len(tk)//2]}, p95 {tk[int(.95*len(tk))]}")
print("types with (tried, usable, used):", stat)
