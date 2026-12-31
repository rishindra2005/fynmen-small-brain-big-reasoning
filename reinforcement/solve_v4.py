"""Offline inference. python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/

Every answer is the text after the last ANSWER: in the model's own output. The puzzle text goes to the model and nowhere else.
weights/base = original Qwen3.5-2B (text part), with two LoRA adapters: weights/adapter (tuned on worked solutions) and weights/adapter2 (short solutions of its own, then GRPO).
Every puzzle: three answers with the first adapter. If they agree, that is the answer. If not: three answers with the second adapter, which is then shown the different answers and asked
twice which one is right (these count double). If no answer has 60% of the votes yet, three more answers with the first adapter and six with the second. The most votes win; ties go to the second.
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
def tally(o, t, c):
    n, first = collections.defaultdict(int), {}
    for g, w in ((o, 1), (t, 1), (c, 2)):
        for x in g:
            if x[0]: n[key(x[0])] += w; first.setdefault(key(x[0]), x[0])
    return n, first
def decide(tuned, orig, comp):
    """The tuned model answers if its first samples agree. Otherwise all answers vote; ties go to the answer the second adapter gave first."""
    if not orig: return tuned[0][0] if unanimous(tuned) else (lambda n, f: f[max(n, key=n.get)] if n else "")(*tally([], tuned, []))
    n, f = tally(orig, tuned, comp); return f[max(n, key=n.get)] if n else ""
def unsure(tuned, orig, comp, stop): n, _ = tally(orig, tuned, comp); return not n or max(n.values()) < stop * sum(n.values())
def compare_prompt(q, g):
    s = {}; [s.setdefault(key(x[0]), x[0]) for x in g if x[0]]
    return q + "\n\nDifferent people gave these answers: " + "; ".join(sorted(s.values())) + ". At most one is right. Work the puzzle out yourself, check which answer fits every condition, and give the right one."

def main():
    ap = argparse.ArgumentParser(); A = ap.add_argument; A("--input", required=True); A("--output-dir", required=True); A("--weights-dir", required=True)
    A("--samples", type=int, default=3, help="answers per model, the first one greedy"); A("--temperature", type=float, default=0.6); A("--max-new", type=int, default=1024)
    A("--compare", type=int, default=2, help="answers of the second adapter after it has seen the candidates"); A("--extra-tuned", type=int, default=3, help="more answers where the vote is still close"); A("--extra-second", type=int, default=6); A("--stop", type=float, default=0.6)
    A("--time-limit", type=float, default=108, help="minutes; no new round starts if it could pass this"); A("--mem", type=float, default=0.8); A("--max-seqs", type=int, default=96); A("--dtype", default="bfloat16", help="use float16 on GPUs without bf16, e.g. T4")
    a = ap.parse_args(); t0 = time.time(); os.makedirs(a.output_dir, exist_ok=True); model, adapter = os.path.join(a.weights_dir, "base"), os.path.abspath(os.path.join(a.weights_dir, "adapter")); sha, n_params = weight_info(a.weights_dir); assert n_params <= 2_000_000_000
    import torch, transformers, vllm; from vllm import LLM, SamplingParams; from vllm.lora.request import LoRARequest; from transformers import AutoTokenizer
    rows = [json.loads(l) for l in open(a.input, encoding="utf-8") if l.strip()]; tok = AutoTokenizer.from_pretrained(model)
    def encode(u): return tok(tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": u}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False).input_ids
    ids = [encode(r["question"]) for r in rows]
    llm = LLM(model=model, dtype=a.dtype, max_model_len=max(map(len, ids)) + a.max_new + 520, gpu_memory_utilization=a.mem, max_num_seqs=a.max_seqs, generation_config="vllm", enable_prefix_caching=False, seed=0, enable_lora=True, max_lora_rank=32, max_loras=1)
    tuned, orig, comp = ([[] for _ in rows] for _ in range(3)); lora, second = LoRARequest("puzzles", 1, adapter), LoRARequest("grpo", 2, adapter + "2")   # each entry: (answer, n_tokens, text)
    def write():
        P = [decide(*g) for g in zip(tuned, orig, comp)]; every = [[("tuned", x) for x in f] + [("second", x) for x in o] + [("compare", x) for x in c] for f, o, c in zip(tuned, orig, comp)]
        with open(os.path.join(a.output_dir, "predictions.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["id", "answer"]); [w.writerow([r["id"], p]) for r, p in zip(rows, P)]
        with open(os.path.join(a.output_dir, "generations.jsonl"), "w", encoding="utf-8") as f:
            for r, g in zip(rows, every): [f.write(json.dumps(dict(id=r["id"], sample=i, model=m, n_tokens=x[1], text=x[2]), ensure_ascii=False) + "\n") for i, (m, x) in enumerate(g)]
        json.dump(dict(n_params=n_params, weight_sha256=sha, n_puzzles=len(rows), n_answered=sum(map(bool, P)), samples=sum(map(len, every)), asked_second=sum(map(bool, orig)), mean_generated_tokens=sum(x[1] for g in every for _, x in g) / max(1, len(rows)), settings=vars(a),
            gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], torch=torch.__version__, transformers=transformers.__version__, vllm=vllm.__version__, python=platform.python_version(), wall_seconds=round(time.time() - t0, 1)), open(os.path.join(a.output_dir, "run_info.json"), "w"), indent=1)
    per = 0.0
    def run(name, G, todo, k, temp, seed, req, prompts=ids):
        nonlocal per
        if k < 1 or not todo: return
        if (time.time() - t0) / 60 + 1.2 * per * k * len(todo) / 60 > a.time_limit: print("time limit: skip", name, flush=True); return
        t = time.time(); P = [dict(prompt_token_ids=prompts[i]) for i in todo]; sp = SamplingParams(n=k, temperature=temp, top_p=0.95 if temp else 1.0, max_tokens=a.max_new, seed=seed, stop_token_ids=[tok.convert_tokens_to_ids("<|im_end|>")])
        try: out = llm.generate(P, sp, use_tqdm=False, lora_request=req)
        except Exception as e:
            if not any(tuned): raise
            print("engine failed, keeping the answers so far:", repr(e)[:300], flush=True); a.time_limit = -1; return
        for i, o in zip(todo, out): G[i] += [(extract_answer(t), len(c.token_ids), t) for c in o.outputs for t in [c.text.rstrip()]]   # a trailing "ANSWER: " with nothing after it would crash the kit's parser
        per = max(per, (time.time() - t) / (k * len(todo))); write(); print(f"{name}: {len(todo)} puzzles x {k} in {time.time()-t:.0f}s", flush=True)
    every = list(range(len(rows))); run("tuned, greedy", tuned, every, 1, 0.0, 0, lora); run("tuned, sampled", tuned, every, a.samples - 1, a.temperature, 1, lora)
    split = [i for i in every if not unanimous(tuned[i])]; run("second, greedy", orig, split, 1, 0.0, 0, second); run("second, sampled", orig, split, a.samples - 1, a.temperature, 1, second)
    asked = [i for i in split if orig[i]]; cp = {i: encode(compare_prompt(rows[i]["question"], tuned[i] + orig[i])) for i in asked}; run("second, compares", comp, asked, a.compare, a.temperature, 2, second, cp)
    close = [i for i in asked if unsure(tuned[i], orig[i], comp[i], a.stop)]; h = a.extra_second // 2
    run("second, extra", orig, close, h, a.temperature, 3, second); run("tuned, extra", tuned, close, a.extra_tuned, a.temperature, 4, lora); run("second, extra", orig, close, a.extra_second - h, a.temperature, 5, second)
    write(); print(json.dumps(json.load(open(os.path.join(a.output_dir, "run_info.json"))))[:900])
if __name__ == "__main__": main()
