"""build_data.py: writes data/<name>/{train,val}.jsonl for the held-out run (A) and the final run (F), and data/eval.jsonl (seen / harder / unseen proxy)."""
import sys, json, re, random, collections, os, argparse
sys.path.insert(0, "datagen"); sys.path.insert(0, "../starter_kit/small_brain_big_reasoning_starter_kit"); sys.dont_write_bytecode = True
import gen, gen2; from explicit import rewrite; from evaluate import normalize_answer, extract_answer
from tokenizers import Tokenizer
T = Tokenizer.from_file(os.environ.get("BASE_DIR", "../bakeoff/models/qwen35") + "/tokenizer.json"); nt = lambda s: len(T.encode(s).ids)
K = "../starter_kit/small_brain_big_reasoning_starter_kit/data/"; load = lambda p: [json.loads(l) for l in open(p)]
HELD = {"n_knights", "n_one_truth", "n_ranking", "n_row_rank", "n_venn", "n_ages", "n_schedule_len", "n_syllogism", "u_knights_knaves", "rg_knights_knaves", "u_height_order", "u_venn", "u_ages", "u_task_schedule", "rg_course_schedule", "rg_syllogism"}
D = "Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday"
def squeeze(sol):
    """kit scheduling solution -> 'c7: Kabir = Thu.' lines (same deductions, premises dropped)"""
    out = []
    for l in sol.splitlines():
        if l.startswith("Track the possible"): out.append("One item of each kind per day."); continue
        m = re.match(r"- (?:.*?so by |By )clues? ([\d, and]+), (.*)$", l); o = re.match(r"- The only day left for (.*) is (\w+)\.$", l)
        if m: k, b = "c" + m[1].strip(), m[2]
        elif o: k, b = "left", f"{o[1]} is on {o[2]}."
        elif l.startswith("- "): return None
        else: out.append(l); continue
        b = re.sub(rf"(?:{D})(?:, (?:{D}))*(?: or (?:{D}))?", lambda z: "/".join(d[:3] for d in re.findall(D, z[0])), b)
        b = re.sub(r" (?:must be|can only be) on ", " in ", b); b = re.sub(r" is on ", " = ", b); b = re.sub(r" is not on ", " not ", b)
        b = re.sub(r"\b[Tt]he (?:exam|meeting|class|interview) in (\w+)", r"\1", b); b = re.sub(r"\b[Tt]he ([\w ]+?) (?:exam|meeting|class|interview)\b", r"\1", b); b = re.sub(r"'s (?:exam|meeting|class|interview)\b", "", b)
        out.append(f"{k}: {b.replace(' and ', ', ')}")
    return "\n".join(out)
def kit(r):
    s = r["solution"]
    if r["family"] == "scheduling": s = squeeze(s)
    return s and dict(id=r["id"], family=r["family"], src="kit", question=r["question"], solution=s, answer=r["answer"], answer_type=r["answer_type"])
def own(f, n, seen, tag=""):
    fn = getattr(gen if f.startswith("h_") else gen2, f); out = []; t = 0
    while len(out) < n and t < 400 * n:
        t += 1
        try: o = fn()
        except gen.Skip: continue
        if o[0] in seen or nt(o[3]) > 850: continue
        seen.add(o[0]); out.append(dict(id=f"{f}{tag}-{len(out)}", family=f, src="own", question=o[0], solution=o[3].strip() + f"\nANSWER: {o[1]}", answer=o[1], answer_type=o[2]))
    return out
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--kit", type=int, default=600); ap.add_argument("--harder", type=int, default=420); ap.add_argument("--new", type=int, default=170); ap.add_argument("--self", type=int, default=5000); ap.add_argument("--seed", type=int, default=7); a = ap.parse_args()
    rng = random.Random(a.seed); gen.R.seed(a.seed); seen = set(); H = [f for f in vars(gen) if f.startswith("h_")]; NN = [f for f in vars(gen2) if f.startswith("n_")]
    # evaluation set first, so nothing in it can reach training
    dev = load(K + "dev.jsonl"); by = collections.defaultdict(list); [by[r["family"]].append(r) for r in dev]; ev = []; vk = []
    for f, v in by.items(): rng.shuffle(v); ev += [dict(id=r["id"], family=f, split="seen", question=r["question"], answer=r["answer"], answer_type=r["answer_type"]) for r in v[:20]]; vk += [x for x in map(kit, v[20:36]) if x]
    for f in H: ev += [dict(r, split="harder", id="ev-" + r["id"]) for r in own(f, 20, seen)]
    for f in sorted(HELD & set(NN)): ev += [dict(r, split="unseen", id="ev-" + r["id"]) for r in own(f, 20, seen)]
    seen |= {r["question"] for r in dev} | {r["question"] for r in load("data/eval.jsonl")}
    vo = [x for f in H + NN for x in own(f, 10, seen, "-val")]
    tr = load(K + "train.jsonl"); rng.shuffle(tr); c = collections.Counter(); kt = []; w = {"scheduling": 2, "seating": 1.7, "coding": 1.5, "calendar": 1.2}
    bad = 0
    for r in tr:
        if c[r["family"]] < a.kit * w.get(r["family"], 1):
            x = kit(r)
            if x: kt.append(x); c[r["family"]] += 1
            else: bad += 1
    ho = [x for f in H for x in own(f, int(a.harder * (1.6 if f in ("h_scheduling", "h_seating") else 1)), seen)]; no = [x for f in NN for x in own(f, a.new, seen)]
    ss = []; p = "data/self_solved.jsonl"; stat = collections.Counter()
    for r in (load(p) if os.path.exists(p) else []):
        g = [s for s in r["samples"] if s["ok"] and 12 <= s["n"] <= 450 and "wait" not in s["text"].lower()]; stat[r["family"], bool(g)] += 1
        if g:
            s = min(g, key=lambda s: s["n"]); L = [l for l in s["text"].strip().splitlines()]
            if L[-1].upper().startswith("ANSWER:"): ss.append(dict(id=r["id"], family=r["family"], src="self", question=r["question"], solution="\n".join(L), answer=r["answer"], answer_type=""))
    rng.shuffle(ss); cap = collections.Counter(); s2 = []
    for x in ss:
        if cap[x["family"]] < 160 and len(s2) < a.self: cap[x["family"]] += 1; s2.append(x)
    allr = kt + ho + no + s2
    for r in allr + vo + vk:
        if r["src"] in ("kit", "own"): r["solution"] = rewrite(r["solution"])
    for r in allr + vo + vk:   # every training answer must survive the official extraction
        e = extract_answer(r["solution"])
        if r["answer_type"]: assert normalize_answer(e, r["answer_type"]) == normalize_answer(r["answer"], r["answer_type"]) != "", r
    for name, keep in (("A", lambda r: r["family"] not in HELD), ("F", lambda r: True)):
        X = [r for r in allr if keep(r)]; rng.shuffle(X); os.makedirs(f"data/{name}", exist_ok=True)
        for fn, Y in (("train", X), ("val", [r for r in vk + vo if keep(r)])):
            with open(f"data/{name}/{fn}.jsonl", "w") as f: [f.write(json.dumps(r, ensure_ascii=False) + "\n") for r in Y]
        open(f"data/{name}/data_marker.txt", "w").write(name); tk = [nt(r["solution"]) for r in X]; tk.sort()
        print(name, len(X), "rows", dict(collections.Counter(r["src"] for r in X)), len({r["family"] for r in X}), "families; solution tokens total", sum(tk), "median", tk[len(tk)//2], "p95", tk[int(.95*len(tk))], "max", tk[-1])
    with open("data/eval_new.jsonl", "w") as f: [f.write(json.dumps({k: v for k, v in r.items() if k != "solution"}, ensure_ascii=False) + "\n") for r in ev]
    print("eval", collections.Counter(r["split"] for r in ev), "| kit scheduling not compressible:", bad); print("self-solved families usable:", {f: n for (f, o), n in sorted(stat.items()) if o})
    x = next(r for r in kt if r["family"] == "scheduling"); print("--- compressed kit example\n" + x["question"][-700:] + "\n>>\n" + x["solution"])
