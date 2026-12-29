"""score.py OUTDIR [--data data/eval.jsonl]: official metric on the proxy set (seen / harder / unseen), greedy vs vote, failure reasons; writes OUTDIR/score.json and failures.jsonl"""
import sys, json, csv, collections, argparse; sys.path.insert(0, "../starter_kit/small_brain_big_reasoning_starter_kit"); sys.dont_write_bytecode = True
from evaluate import score, extract_answer, normalize_answer
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--data", default="data/eval.jsonl"); a = ap.parse_args()
E = [json.loads(l) for l in open(a.data)]; G = collections.defaultdict(list); [G[g["id"]].append(g) for g in map(json.loads, open(a.out + "/generations.jsonl"))]
P = dict(csv.reader(open(a.out + "/predictions.csv"))); res = {}
for nm, pr in (("greedy", {i: extract_answer(g[0]["text"]) for i, g in G.items()}), ("vote", P)):
    o, s, per = score(pr, E); res[nm] = dict(objective=round(o, 4), **{k: round(v, 3) for k, v in s.items()}); print(nm, res[nm])
    if nm == "vote": fam = {k: {f: f"{c}/{t}" for f, (c, t) in sorted(v.items())} for k, v in per.items()}; [print("  ", k, v) for k, v in fam.items()]
ok = lambda e, x: normalize_answer(x, e["answer_type"]) == normalize_answer(e["answer"], e["answer_type"]) != ""
W = [(e, G[e["id"]][0]) for e in E if not ok(e, extract_answer(G[e["id"]][0]["text"]))]
res["greedy_wrong"] = dict(n=len(W), cap=sum(g["n_tokens"] >= 1024 for _, g in W), no_answer=sum(g["n_tokens"] < 1024 and not extract_answer(g["text"]) for _, g in W)); res["mean_tokens_greedy"] = round(sum(G[e["id"]][0]["n_tokens"] for e in E) / len(E)); res["any_sample_right"] = round(sum(any(ok(e, extract_answer(g["text"])) for g in G[e["id"]]) for e in E) / len(E), 3)
print({k: res[k] for k in ("greedy_wrong", "mean_tokens_greedy", "any_sample_right")}); json.dump(dict(res, families=fam), open(a.out + "/score.json", "w"), indent=1)
with open(a.out + "/failures.jsonl", "w") as f: [f.write(json.dumps(dict(id=e["id"], split=e["split"], question=e["question"], gold=e["answer"], got=extract_answer(g["text"]), n=g["n_tokens"], text=g["text"]), ensure_ascii=False) + "\n") for e, g in W]
