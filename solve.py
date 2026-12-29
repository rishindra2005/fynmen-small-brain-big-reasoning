"""Offline inference. python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/

Every answer is the text after the last ANSWER: in the model's own output. The puzzle text goes to the model and nowhere else.
weights/base = original Qwen3.5-2B (text part), weights/adapter = our LoRA. Every puzzle: three answers with the adapter on.
If they agree, that is the answer. If not, three answers with the adapter off, and their majority wins.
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
def unanimous(g): return len({key(x[0]) for x in g}) == 1 and bool(g) and bool(g[0][0])
def vote(g):   # majority of the answers; ties go to the earliest sample, i.e. the greedy one
    c = collections.Counter(key(x[0]) for x in g if x[0])
    return next((x[0] for x in g if x[0] and c[key(x[0])] == max(c.values())), "")
def decide(tuned, orig):
    """The tuned model answers if its samples agree. If they do not, the puzzle is unfamiliar to it and the original model decides."""
    return tuned[0][0] if unanimous(tuned) else vote(orig) or vote(tuned)

def main():
    ap = argparse.ArgumentParser(); A = ap.add_argument; A("--input", required=True); A("--output-dir", required=True); A("--weights-dir", required=True)
    A("--samples", type=int, default=3, help="answers per model, the first one greedy"); A("--temperature", type=float, default=0.6); A("--max-new", type=int, default=1024)
    A("--time-limit", type=float, default=95, help="minutes; no new round starts if it could pass this"); A("--mem", type=float, default=0.8); A("--max-seqs", type=int, default=96); A("--dtype", default="bfloat16", help="use float16 on GPUs without bf16, e.g. T4")
    a = ap.parse_args(); t0 = time.time(); os.makedirs(a.output_dir, exist_ok=True); model, adapter = os.path.join(a.weights_dir, "base"), os.path.abspath(os.path.join(a.weights_dir, "adapter")); sha, n_params = weight_info(a.weights_dir); assert n_params <= 2_000_000_000
    import torch, transformers, vllm; from vllm import LLM, SamplingParams; from vllm.lora.request import LoRARequest; from transformers import AutoTokenizer
    rows = [json.loads(l) for l in open(a.input, encoding="utf-8") if l.strip()]; tok = AutoTokenizer.from_pretrained(model)
    ids = [tok(tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["question"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False).input_ids for r in rows]
    llm = LLM(model=model, dtype=a.dtype, max_model_len=max(map(len, ids)) + a.max_new + 8, gpu_memory_utilization=a.mem, max_num_seqs=a.max_seqs, generation_config="vllm", enable_prefix_caching=False, seed=0, enable_lora=True, max_lora_rank=32, max_loras=1)
    tuned, orig = [[] for _ in rows], [[] for _ in rows]; lora = LoRARequest("puzzles", 1, adapter)   # each entry: (answer, n_tokens, text)
    def write():
        P = [decide(f, o) for f, o in zip(tuned, orig)]; every = [[("tuned", x) for x in f] + [("original", x) for x in o] for f, o in zip(tuned, orig)]
        with open(os.path.join(a.output_dir, "predictions.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["id", "answer"]); [w.writerow([r["id"], p]) for r, p in zip(rows, P)]
        with open(os.path.join(a.output_dir, "generations.jsonl"), "w", encoding="utf-8") as f:
            for r, g in zip(rows, every): [f.write(json.dumps(dict(id=r["id"], sample=i, model=m, n_tokens=x[1], text=x[2]), ensure_ascii=False) + "\n") for i, (m, x) in enumerate(g)]
        json.dump(dict(n_params=n_params, weight_sha256=sha, n_puzzles=len(rows), n_answered=sum(map(bool, P)), samples=sum(map(len, every)), asked_original=sum(map(bool, orig)), mean_generated_tokens=sum(x[1] for g in every for _, x in g) / max(1, len(rows)), settings=vars(a),
            gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], torch=torch.__version__, transformers=transformers.__version__, vllm=vllm.__version__, python=platform.python_version(), wall_seconds=round(time.time() - t0, 1)), open(os.path.join(a.output_dir, "run_info.json"), "w"), indent=1)
    per = 0.0
    def run(name, G, todo, k, temp, seed, req):
        nonlocal per
        if k < 1 or not todo: return
        if (time.time() - t0) / 60 + 1.5 * per * k * len(todo) / 60 > a.time_limit: print("time limit: skip", name, flush=True); return
        t = time.time(); P = [dict(prompt_token_ids=ids[i]) for i in todo]; sp = SamplingParams(n=k, temperature=temp, top_p=0.95 if temp else 1.0, max_tokens=a.max_new, seed=seed, stop_token_ids=[tok.convert_tokens_to_ids("<|im_end|>")])
        try: out = llm.generate(P, sp, use_tqdm=False, lora_request=req)
        except Exception as e:
            if not any(tuned): raise
            print("engine failed, keeping the answers so far:", repr(e)[:300], flush=True); a.time_limit = -1; return
        for i, o in zip(todo, out): G[i] += [(extract_answer(t), len(c.token_ids), t) for c in o.outputs for t in [c.text.rstrip()]]   # a trailing "ANSWER: " with nothing after it would crash the kit's parser
        per = max(per, (time.time() - t) / (k * len(todo))); write(); print(f"{name}: {len(todo)} puzzles x {k} in {time.time()-t:.0f}s", flush=True)
    every = list(range(len(rows))); run("tuned, greedy", tuned, every, 1, 0.0, 0, lora); run("tuned, sampled", tuned, every, a.samples - 1, a.temperature, 1, lora)
    split = [i for i in every if not unanimous(tuned[i])]; run("original, greedy", orig, split, 1, 0.0, 0, None); run("original, sampled", orig, split, a.samples - 1, a.temperature, 1, None)
    write(); print(json.dumps(json.load(open(os.path.join(a.output_dir, "run_info.json"))))[:900])
if __name__ == "__main__": main()
