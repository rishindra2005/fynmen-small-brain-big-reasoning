"""build_final.py: F2 = F + remaining self-solved + open data (all types). A4 = same recipe without the 19 held-out test types or look-alikes."""
import sys, json, random, collections, os, re; sys.path.insert(0, "datagen"); sys.path.insert(0, "../starter_kit/small_brain_big_reasoning_starter_kit"); sys.dont_write_bytecode = True
from build_data import load, nt, HELD; from evaluate import extract_answer, normalize_answer
rng = random.Random(5); X = HELD | {"u_" + f for f in "knights_knaves height_order venn ages task_schedule balance_scale clock_angle digit_count knight_moves".split()}
ev = {r["question"] for p in ("data/eval.jsonl", "data/eval2.jsonl", "data/F/val.jsonl") for r in load(p)}
F = [r for r in load("data/F/train.jsonl") if r["question"] not in ev]; have = {r["question"] for r in F}; F = list({r["question"]: r for r in F}.values()); extra = []; cap = collections.Counter(r["family"] for r in F if r["src"] == "self")
for r in load("data/self_solved.jsonl"):
    g = [s for s in r["samples"] if s["ok"] and 12 <= s["n"] <= 450 and "wait" not in s["text"].lower()]
    if g and r["question"] not in have and r["question"] not in ev and cap[r["family"]] < 300:
        L = min(g, key=lambda s: s["n"])["text"].strip().splitlines()
        if L[-1].upper().startswith("ANSWER:"): cap[r["family"]] += 1; have.add(r["question"]); extra.append(dict(id=r["id"], family=r["family"], src="self", question=r["question"], solution="\n".join(L), answer=r["answer"], answer_type=""))
O = [r for r in load("data/open.jsonl") if nt(r["solution"]) < 320 and r["question"] not in ev]; O = [r for r in O if r["family"] == "open_gsm8k"][:3500] + [r for r in O if r["family"] == "open_aqua"][:4500]
for r in O: assert normalize_answer(extract_answer(r["solution"]), r["answer_type"]) == normalize_answer(r["answer"], r["answer_type"]) != "", r
like = re.compile(r"\bages?\b|years? (old|ago|hence)|older|younger|neither|\bboth\b|clock|hour hand|\bliar|knight|balance|tallest|\brank", re.I)
F2 = F + extra + O; A4 = [r for r in F2 if r["family"] not in X and not (r["src"] == "open" and like.search(r["question"]))]
for n, T, v in (("F2", F2, "data/F/val.jsonl"), ("A4", A4, "data/A3/val.jsonl")):
    rng.shuffle(T); os.makedirs(f"data/up_{n.lower()}", exist_ok=True); d = f"data/up_{n.lower()}"
    with open(d + "/train.jsonl", "w") as f: [f.write(json.dumps(r, ensure_ascii=False) + "\n") for r in T]
    open(d + "/val.jsonl", "w").write(open(v).read()); open(d + "/data_marker.txt", "w").write(n); json.dump(dict(title=f"innov-sbbr-{n.lower()}", id=os.environ.get("KAGGLE_USERNAME", "USER") + f"/innov-sbbr-{n.lower()}", licenses=[dict(name="other")]), open(d + "/dataset-metadata.json", "w"))
    q = {r["question"] for r in T}; tk = sorted(nt(r["solution"]) for r in T); print(n, len(T), dict(collections.Counter(r["src"] for r in T)), len({r["family"] for r in T}), "families, dupes", len(T) - len(q), "test overlap", len(q & ev), "tokens", sum(tk), "median", tk[len(tk)//2], "max", tk[-1], "held-out types present:", sorted({r["family"] for r in T} & X) if n == "A4" else "-")
