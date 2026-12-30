"""build_rft_q.py -> data/rft_q.jsonl: new puzzles of the weak families for the tuned model to attempt several times (rejection sampling). None used before in training or tests."""
import sys, json, random, collections, glob; sys.path.insert(0, "datagen"); sys.dont_write_bytecode = True
import gen; from build_data import own, load, K
gen.R.seed(300127); rng = random.Random(300127); ev = {r["question"] for f in ("eval", "eval2", "novel", "fresh", "novel2") for r in load(f"data/{f}.jsonl")} | {r["question"] for r in load("data/F/val.jsonl")}
used = {r["question"] for p in glob.glob("data/*/train.jsonl") for r in load(p)} | ev; tr = [r for r in load(K + "train.jsonl") if r["question"] not in used]; print("kit puzzles never used:", collections.Counter(r["family"] for r in tr)); rng.shuffle(tr)
want = dict(coding=450, calendar=350, scheduling=450, seating=450, series=200); c = collections.Counter(); out = []; seen = set(used)
for r in tr:
    if c[r["family"]] < want.get(r["family"], 0): c[r["family"]] += 1; seen.add(r["question"]); out.append(r)
for f, n in dict(h_coding=450, h_calendar=350, h_scheduling=400, h_seating=400, h_series=250).items(): out += own(f, n, seen, "-r")
for f, w in want.items():   # kit exhausted: the difference comes from the harder generator only, never from a test file
    if c[f] < w: print("short of", f, w - c[f])
out = [dict(id=f"rft-{i}", family=r["family"], question=r["question"], answer=r["answer"], answer_type=r["answer_type"]) for i, r in enumerate(out)]; rng.shuffle(out)
assert not {r["question"] for r in out} & used; open("data/rft_q.jsonl", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out)); print(len(out), collections.Counter(r["family"] for r in out), collections.Counter(r["answer_type"] for r in out))
