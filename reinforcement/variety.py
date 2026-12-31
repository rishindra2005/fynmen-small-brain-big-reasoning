"""probe.py RUN: is the model converging to one way of answering? One row per round, from the answers it wrote. Written to RUN/diversity.jsonl"""
import collections, glob, json, math, re, sys, zlib; R = sys.argv[1]; fam = {r["id"]: r["family"] for r in map(json.loads, open(json.load(open(R + "/setup.json"))["train"]))}; out = open(R + "/diversity.jsonl", "w")
W = lambda t: re.findall(r"[a-z]+", t.lower())
for p in sorted(glob.glob(R + "/roll/it-???.jsonl")):
    G = collections.defaultdict(list); [G[x["id"]].append(x) for x in map(json.loads, open(p))]; X = [x for g in G.values() for x in g]
    if not X: continue
    last = lambda t: re.sub(r"[\s*`.]", "", t.rsplit("ANSWER:", 1)[1].lower()) if "ANSWER:" in t else None
    da = [len({last(x["text"]) for x in g if last(x["text"])}) for g in G.values()]; op = collections.Counter(" ".join(W(x["text"])[:4]) for x in X); H = -sum(n / len(X) * math.log2(n / len(X)) for n in op.values())
    same = [];   # how alike two answers to the same puzzle are: shared word triples
    for g in G.values():
        T = [set(zip(w, w[1:], w[2:])) for w in (W(x["text"]) for x in g[:4])]; same += [len(a & b) / max(1, len(a | b)) for i, a in enumerate(T) for b in T[:i]]
    F = collections.defaultdict(set); [F[fam.get(i, "?")].update(zip(w, w[1:], w[2:], w[3:])) for i, g in G.items() for x in g[:2] for w in [W(x["text"])]]; K = [F[a] for a in sorted(F)]; cross = [len(a & b) / max(1, min(len(a), len(b))) for i, a in enumerate(K) for b in K[:i]]
    loop = sum(not x["finished"] and len(zlib.compress(x["text"][-1500:].encode())) < 260 for x in X) / len(X)
    r = dict(round=int(p[-9:-6]), different_answers=round(sum(da) / len(da), 2), openings_bits=round(H, 2), top_opening=round(op.most_common(1)[0][1] / len(X), 3), alike_same_puzzle=round(sum(same) / max(1, len(same)), 3), alike_across_types=round(sum(cross) / max(1, len(cross)), 4), loops=round(loop, 3), logp=round(sum(sum(x["logp"]) for x in X) / sum(len(x["logp"]) for x in X), 3)); out.write(json.dumps(r) + "\n"); print(r)
