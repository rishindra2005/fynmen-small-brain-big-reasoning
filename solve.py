"""Offline inference. python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/   (weights/base = merged model)

Every answer is the text after the last ANSWER: in the model's own output. The puzzle text goes to the model and nowhere else.
Voting: each puzzle gets --first samples (sample 0 is greedy). Only puzzles whose samples disagree get more, up to --most.
"""
import argparse, collections, csv, glob, hashlib, json, os, platform, re, struct, time
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0"); os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
SYSTEM = ("You are an expert at logic and aptitude puzzles. Solve the puzzle step by step, "
          "concisely. Finish with a final line of the form 'ANSWER: <answer>'.")
ANSWER_RE = re.compile(r"ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE); NESTED_RE = re.compile(r"[*_`#\s]*(?:final\s+)?ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)
def extract_answer(text):
    m = ANSWER_RE.findall(text or ""); a = (m[-1].strip().splitlines() or [""])[0].strip() if m else ""; n = NESTED_RE.match(a)
    while n: a = n.group(1).strip(); n = NESTED_RE.match(a)
    return a[:64]
def key(a): return re.sub(r"[\s,₹*`\"'\-]+|\.$", "", a.lower()) if not re.fullmatch(r"\s*-\d.*", a) else "-" + re.sub(r"[\s,\-]+|\.$", "", a)
def weight_info(root):
    out, n = {}, 0
    for p in sorted(glob.glob(os.path.join(root, "**", "*.safetensors"), recursive=True)):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            hd = json.loads(f.read(struct.unpack("<Q", f.read(8))[0])); f.seek(0)
            for c in iter(lambda: f.read(1 << 24), b""): h.update(c)
        for k, v in hd.items():
            if k != "__metadata__":
                x = 1
                for d in v["shape"]: x *= d
                n += x
        out[os.path.relpath(p, root)] = h.hexdigest()
    return out, n
def settled_vote(g, first, most):
    if len(g) >= most: return True
    if len(g) < first: return False
    c = collections.Counter(key(x) for x, _, _ in g if x)
    if not c: return False
    if len(c) == 1 and max(c.values()) == len(g): return True
    # Ties go to the earliest sample. Stop only if no rival can win,
    # even if every remaining draw votes for that rival.
    leader = max(c, key=c.get)
    remaining = most - len(g)
    if remaining > c[leader]: return False
    earlier = True
    for answer, count in c.items():
        if answer == leader:
            earlier = False
        elif count + remaining + int(earlier) > c[leader]:
            return False
    return True

def main():
    ap = argparse.ArgumentParser(); A = ap.add_argument; A("--input", required=True); A("--output-dir", required=True); A("--weights-dir", required=True)
    A("--first", type=int, default=3); A("--most", type=int, default=5); A("--temperature", type=float, default=0.6); A("--max-new", type=int, default=1024)
    A("--time-limit", type=float, default=95, help="minutes; no new sampling round starts if it could pass this"); A("--mem", type=float, default=0.85); A("--max-seqs", type=int, default=192); A("--dtype", default="bfloat16", help="use float16 on GPUs without bf16, e.g. T4")
    a = ap.parse_args(); t0 = time.time(); os.makedirs(a.output_dir, exist_ok=True); model = os.path.join(a.weights_dir, "base"); sha, n_params = weight_info(a.weights_dir); assert n_params <= 2_000_000_000
    import torch, transformers, vllm; from vllm import LLM, SamplingParams; from transformers import AutoTokenizer
    rows = [json.loads(l) for l in open(a.input, encoding="utf-8") if l.strip()]; tok = AutoTokenizer.from_pretrained(model)
    ids = [tok(tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["question"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False).input_ids for r in rows]
    llm = LLM(model=model, dtype=a.dtype, max_model_len=max(map(len, ids)) + a.max_new + 8, gpu_memory_utilization=a.mem, max_num_seqs=a.max_seqs, generation_config="vllm", enable_prefix_caching=False, seed=0)
    G = [[] for _ in rows]   # (answer, n_tokens, text)
    def write():
        with open(os.path.join(a.output_dir, "predictions.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["id", "answer"]); [w.writerow([r["id"], vote(g)]) for r, g in zip(rows, G)]
        with open(os.path.join(a.output_dir, "generations.jsonl"), "w", encoding="utf-8") as f:
            for r, g in zip(rows, G): [f.write(json.dumps(dict(id=r["id"], sample=i, n_tokens=n, text=t), ensure_ascii=False) + "\n") for i, (_, n, t) in enumerate(g)]
        tot = sum(n for g in G for _, n, _ in g)
        json.dump(dict(n_params=n_params, weight_sha256=sha, n_puzzles=len(rows), n_answered=sum(bool(vote(g)) for g in G), samples=sum(map(len, G)), mean_generated_tokens=tot / max(1, len(rows)), settings=vars(a),
            gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], torch=torch.__version__, transformers=transformers.__version__, vllm=vllm.__version__, python=platform.python_version(), wall_seconds=round(time.time() - t0, 1)), open(os.path.join(a.output_dir, "run_info.json"), "w"), indent=1)
    def vote(g):
        c = collections.Counter(key(x) for x, _, _ in g if x)
        if not c: return ""
        top = max(c.values()); return next(x for x, _, _ in g if x and c[key(x)] == top)   # ties: earliest sample, i.e. greedy first
    def settled(g):
        return settled_vote(g, a.first, a.most)
    def run(todo, k, temp, seed):
        P = [dict(prompt_token_ids=ids[i]) for i in todo]; sp = SamplingParams(n=k, temperature=temp, top_p=0.95 if temp else 1.0, max_tokens=a.max_new, seed=seed, stop_token_ids=[tok.convert_tokens_to_ids("<|im_end|>")])
        for i, o in zip(todo, llm.generate(P, sp, use_tqdm=False)): G[i] += [(extract_answer(t), len(c.token_ids), t) for c in o.outputs for t in [c.text.rstrip()]]   # a trailing "ANSWER: " with nothing after it would crash the kit's parser
    allr = list(range(len(rows))); t = time.time(); run(allr, 1, 0.0, 0); per = (time.time() - t) / max(1, len(rows)); write(); print(f"greedy done in {time.time()-t:.0f}s", flush=True); r = 1
    plan = [a.first - 1] + [2] * ((a.most - a.first + 1) // 2)
    for k in plan:
        todo = [i for i in allr if not settled(G[i])] if r > 1 else allr
        if k < 1 or not todo: continue
        if (time.time() - t0) / 60 + 1.5 * per * k * len(todo) / 60 > a.time_limit: print("time limit: stop sampling", flush=True); break
        t = time.time(); run(todo, k, a.temperature, r); per = max((time.time() - t) / (k * len(todo)), per * 0.3); write(); r += 1; print(f"round {r}: {len(todo)} puzzles x {k} in {time.time()-t:.0f}s", flush=True)
    write(); print(json.dumps(json.load(open(os.path.join(a.output_dir, "run_info.json"))))[:900])
if __name__ == "__main__": main()
