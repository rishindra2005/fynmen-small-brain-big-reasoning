"""build_fresh.py: data/fresh.jsonl, new puzzles for confirming rules that were chosen on eval2/novel. No overlap with any training or earlier test file."""
import sys, json, random, collections, re
sys.path.insert(0, "datagen"); sys.dont_write_bytecode = True
import gen; from build_data import own, load, K
gen.R.seed(991230); rng = random.Random(991230); old = load("data/eval.jsonl") + load("data/eval2.jsonl") + load("data/novel.jsonl") + load("data/F/val.jsonl"); seen = {r["question"] for r in old + load("data/F/train.jsonl") + load("../submission/data/topup/train.jsonl")}; SEEN0 = frozenset(seen); used = {r["id"] for r in old}; ev = []
by = collections.defaultdict(list); [by[r["family"]].append(r) for r in load(K + "dev.jsonl") if r["id"] not in used and r["question"] not in seen]
for f, v in sorted(by.items()): rng.shuffle(v); ev += [dict(id="f-" + r["id"], family=f, split="seen", question=r["question"], answer=r["answer"], answer_type=r["answer_type"]) for r in v[:30]]
for f in sorted(f for f in vars(gen) if f.startswith("h_")): ev += [dict({k: v for k, v in r.items() if k not in ("solution", "src")}, split="harder", id="f-" + r["id"]) for r in own(f, 30, seen)]
s = open("build_novel.py").read(); s = s.replace("Random(20261229)", "Random(991230)").replace("data/novel.jsonl", "data/novel_fresh.jsonl"); exec(compile(s, "novel", "exec"), {})
ev += [dict(r, id="f-" + r["id"]) for r in load("data/novel_fresh.jsonl") if r["family"] not in ("x_letter_pos", "x_handshakes") and r["question"] not in seen]
n0 = collections.Counter(e["family"] for e in ev); qs, ids, ev2 = set(), set(), []
for e in ev:
    if e["question"] in qs or e["question"] in SEEN0: continue
    if e["id"] in ids: e["id"] += f"-{len(ids)}"
    qs.add(e["question"]); ids.add(e["id"]); ev2.append(e)
ev = ev2; n1 = collections.Counter(e["family"] for e in ev); print("dropped duplicates:", {f: n0[f] - n1[f] for f in n0 if n0[f] != n1[f]})
assert len({e["id"] for e in ev}) == len(ev) == len({e["question"] for e in ev}) and not {e["question"] for e in ev} & SEEN0
open("data/fresh.jsonl", "w").write("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in ev)); print(len(ev), collections.Counter(e["split"] for e in ev), collections.Counter(e["family"] for e in ev))
