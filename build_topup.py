"""build_topup.py: data/up_g = fresh kit puzzles (never used before) with fully explicit steps + fresh harder/new-type puzzles + a replay sample of the varied data."""
import sys, json, random, collections, os; sys.path.insert(0, "datagen"); sys.path.insert(0, "../starter_kit/small_brain_big_reasoning_starter_kit"); sys.dont_write_bytecode = True
import gen, gen2; from build_data import load, nt, own, kit, K; from explicit import rewrite; from evaluate import extract_answer, normalize_answer
rng = random.Random(77); gen.R.seed(77); ev = {r["question"] for p in ("data/eval.jsonl", "data/eval2.jsonl", "data/F/val.jsonl") for r in load(p)}; F2 = load("data/up_f2/train.jsonl"); used = {r["question"] for r in F2} | ev; seen = set(used); out = []; c = collections.Counter()
want = dict(scheduling=2300, seating=1900, coding=2400, calendar=2300, series=1400, blood=900, arith=500, direction=400); tr = load(K + "train.jsonl"); rng.shuffle(tr)
for r in tr:
    if c[r["family"]] < want[r["family"]] and r["question"] not in used:
        x = kit(r)
        if x: c[r["family"]] += 1; out.append(x)
hw = dict(h_scheduling=450, h_seating=450, h_coding=700, h_calendar=500, h_series=400, h_blood=100, h_direction=100, h_arith=150)
for f, n in hw.items(): out += own(f, n, seen, "-g")
for f in [f for f in vars(gen2) if f.startswith("n_")]: out += own(f, {"n_analogy": 250, "n_knights": 180, "n_one_truth": 180}.get(f, 60), seen, "-g")
for r in out: r["solution"] = rewrite(r["solution"])
rep = [r for r in F2 if r["src"] == "self"]; rng.shuffle(rep); op = [r for r in F2 if r["src"] == "open"]; rng.shuffle(op); out += rep[:1700] + op[:900]; rng.shuffle(out)
for r in out:
    if r["answer_type"]: assert normalize_answer(extract_answer(r["solution"]), r["answer_type"]) == normalize_answer(r["answer"], r["answer_type"]) != "", r
q = {r["question"] for r in out}; assert not q & ev; tk = sorted(nt(r["solution"]) for r in out); d = "data/up_g"; os.makedirs(d, exist_ok=True); val = load("data/F/val.jsonl")
for r in val: r["solution"] = rewrite(r["solution"])
for fn, Y in (("train", out), ("val", val)):
    with open(f"{d}/{fn}.jsonl", "w") as f: [f.write(json.dumps(r, ensure_ascii=False) + "\n") for r in Y]
open(d + "/data_marker.txt", "w").write("G"); json.dump(dict(title="innov-sbbr-g", id="KAGGLE_USER/innov-sbbr-g", licenses=[dict(name="other")]), open(d + "/dataset-metadata.json", "w"))
print(len(out), collections.Counter(r["src"] for r in out), "dupes", len(out) - len(q), "tokens", sum(tk), "median", tk[len(tk)//2], "p95", tk[int(.95*len(tk))], "max", tk[-1]); print(dict(c))
