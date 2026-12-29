"""build_eval2.py: larger, less biased test. unseen = 8 own held-out types + 11 third-party held-out types (Udgam test set, Reasoning Gym). Also writes data/A3 = data/A minus the extra held-out types."""
import sys, json, random, collections, os
sys.path.insert(0, "datagen"); sys.dont_write_bytecode = True
import gen, gen2, pyarrow.parquet as pq; from build_data import own, load, K, HELD
gen.R.seed(20271); rng = random.Random(20271); UD = "knights_knaves height_order venn ages task_schedule balance_scale clock_angle digit_count knight_moves".split(); RG = ["rg_syllogism", "rg_course_schedule"]; X = HELD | {"u_" + f for f in UD} | set(RG)
F = load("data/F/train.jsonl"); A = [r for r in load("data/A/train.jsonl") if r["family"] not in X]; AV = [r for r in load("data/A/val.jsonl") if r["family"] not in X]
old = load("data/eval.jsonl"); seen = {r["question"] for r in F + old + load("data/F/val.jsonl")}; ev = []; used = {r["id"] for r in old} | {r["id"] for r in load("data/F/val.jsonl")}
by = collections.defaultdict(list); [by[r["family"]].append(r) for r in load(K + "dev.jsonl") if r["id"] not in used]
for f, v in sorted(by.items()): rng.shuffle(v); ev += [dict(id=r["id"], family=f, split="seen", question=r["question"], answer=r["answer"], answer_type=r["answer_type"]) for r in v[:30]]
def mine(f, n, s): return [dict({k: v for k, v in r.items() if k not in ("solution", "src")}, split=s, id="e2-" + r["id"]) for r in own(f, n, seen)]
for f in sorted(f for f in vars(gen) if f.startswith("h_")): ev += mine(f, 30, "harder")
for f in sorted(f for f in HELD if f.startswith("n_")): ev += mine(f, 40, "unseen")
tr = {r["question"] for r in pq.read_table("../work/raw/udgam_train.parquet").to_pylist()}; T = collections.defaultdict(list); [T[r["family"]].append(r) for r in pq.read_table("../work/raw/udgam_test.parquet").to_pylist() if r["question"] not in tr]
for f in UD:
    v = [r for r in T[f] if r["question"] not in seen]; rng.shuffle(v)
    ty = {"number": "decimal", "names": "sequence"}; ev += [dict(id="u-" + r["id"], family="u_" + f, split="unseen", question=r["question"], answer=r["answer"], answer_type=ty.get(r["answer_type"], r["answer_type"])) for r in v[:40]]
P = collections.defaultdict(list); [P[r["family"]].append(r) for r in load("data/pool.jsonl") if r["question"] not in seen]
for f in RG: v = P[f]; rng.shuffle(v); ev += [dict(id=r["id"], family=f, split="unseen", question=r["question"], answer=r["answer"], answer_type="word") for r in v[:40]]
sys.path.insert(0, K + ".."); from evaluate import normalize_answer
bad = [(e["family"], e["answer_type"], e["answer"]) for e in ev if not normalize_answer(e["answer"], e["answer_type"])]; print("ungradable golds:", len(bad), bad[:5])
ev = [e for e in ev if normalize_answer(e["answer"], e["answer_type"])]; assert len({e["id"] for e in ev}) == len(ev); os.makedirs("data/A3", exist_ok=True)
q = {e["question"] for e in ev}; assert not q & {r["question"] for r in A + F}
for p, Y in (("data/eval2.jsonl", ev), ("data/A3/train.jsonl", A), ("data/A3/val.jsonl", AV)):
    with open(p, "w") as f: [f.write(json.dumps(r, ensure_ascii=False) + "\n") for r in Y]
open("data/A3/data_marker.txt", "w").write("A3"); c = collections.Counter((e["split"], e["family"]) for e in ev); print(len(ev), collections.Counter(e["split"] for e in ev)); print({f: n for (s, f), n in c.items() if s == "unseen"}); print("A3 rows", len(A))
for f, v in P.items():
    if f in RG: print(f, repr(v[0]["question"][-160:]), v[0]["answer"], collections.Counter(r["answer"] for r in v).most_common(3))
for f in UD: g = collections.Counter(e["answer"] for e in ev if e["family"] == "u_" + f); print(f, "most common answers", g.most_common(2))
