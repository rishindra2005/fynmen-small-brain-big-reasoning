"""python setup.py RUN START_ADAPTER -> puzzles the original model sometimes gets right (0 < share < 1), any type except the x_/y_ test designs; and a fixed development test."""
import collections, glob, json, os, random, sys; H = os.path.dirname(os.path.abspath(__file__)); os.chdir(H + "/.."); R, init = sys.argv[1:3]; os.makedirs(R, exist_ok=True); J = lambda p: [json.loads(l) for l in open(p)]
ev = {r["question"] for f in ("eval", "eval2", "novel", "fresh", "novel2") for r in J(f"data/{f}.jsonl")}; Q = {}; n = 0
for p in sorted(glob.glob("colab/out/breadth[0-9].jsonl") + glob.glob("colab/out/open2_[0-9].jsonl")) + ["data/self_solved.jsonl"]:
    for r in J(p):
        n += 1; k = sum(s["ok"] for s in r["samples"]) / len(r["samples"]); assert r["family"][:2] not in ("x_", "y_")
        if 0 < k < 1 and r["question"] not in ev and r["question"] not in Q: Q[r["question"]] = {x: r.get(x) for x in ("id", "family", "question", "answer", "answer_type")}
c = collections.defaultdict(set); [c[r["family"]].add(str(r["answer"]).lower()) for r in Q.values()]; T = [r for r in Q.values() if len(c[r["family"]]) > 4]   # with few possible answers a guess would be rewarded
import re; [r.update(answer_type="decimal" if re.fullmatch(r"[+-]?[\d,]*\.?\d+", str(r["answer"]).strip()) else "word") for r in T]
seen = set(); T = [r for r in T if not (r["id"] in seen or seen.add(r["id"]))]; rng = random.Random(5); N = collections.defaultdict(list); [N[r["family"]].append(r) for r in J("data/novel.jsonl")]
V = [dict(r, split="new") for f, v in sorted(N.items()) for r in rng.sample(v, 14)]; K = [r for r in J("data/eval2.jsonl") if r["split"] in ("seen", "harder")]; V += [dict(r, split="known") for r in rng.sample(K, 48)]
for f, X in (("train", T), ("test", V)): open(f"{R}/{f}.jsonl", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in X))
json.dump(dict(base=os.path.abspath("../freeze/v3/base"), init=os.path.abspath(init), train=os.path.abspath(R + "/train.jsonl"), test=os.path.abspath(R + "/test.jsonl"), dtype="bfloat16", mem=0.80), open(R + "/setup.json", "w"), indent=1); print(f"{n} looked at, {len(T)} puzzles of {len({r['family'] for r in T})} types; test {len(V)}")
