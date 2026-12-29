"""Base model solves the pool briefly; every sample is stored with its verdict. Resumable. self_solve.py --n 3"""
import argparse, json, os, sys, time, re
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from solve import SYSTEM, extract_answer
BASE = os.environ.get("BASE_DIR", "../bakeoff/models/qwen35")   # local copy of Qwen/Qwen3.5-2B
BRIEF = (" Be brief: plain text, no headings, no LaTeX, no restating the question; short working lines that keep track of the current state, "
         "and never second-guess a finished step.")
def same(a, b):  # numbers by value, everything else by normalised text
    n = lambda s: re.sub(r"\s*,\s*", ", ", re.sub(r"\s+", " ", str(s).strip().lower().rstrip(".")))
    try: return float(a.replace(",", "")) == float(b.replace(",", ""))
    except ValueError: return n(a) == n(b)
def ok(r, a):
    a = a.strip().strip("*`_ \"'").rstrip(".").strip("*`_ ")
    if not a: return False
    if r["src"] == "udgam": return same(a, r["answer"])
    n = lambda s: re.sub(r"\s+", " ", s.strip().lower().rstrip("."))
    if n(a) == n(r["answer"]): return True
    try: return abs(float(a.replace(",", "")) - float(r["answer"].replace(",", ""))) < 1e-9
    except ValueError: return False
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=3); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    from vllm import LLM, SamplingParams; from transformers import AutoTokenizer
    P = BASE; tok = AutoTokenizer.from_pretrained(P); R = [json.loads(l) for l in open("data/pool.jsonl")]
    O = "data/self_solved.jsonl"; done = {json.loads(l)["id"] for l in open(O)} if os.path.exists(O) else set(); R = [r for r in R if r["id"] not in done]
    if a.limit: R = R[:a.limit]
    llm = LLM(model=P, dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.82, max_num_seqs=128, generation_config="vllm", language_model_only=True, enable_prefix_caching=False)
    sp = SamplingParams(n=a.n, temperature=0.7, top_p=0.95, max_tokens=600); t = time.time(); tot = good = 0
    for i in range(0, len(R), 300):
        B = R[i:i+300]
        B = [r for r in B if len(tok(r["question"]).input_ids) < 1000]
        pr = [tok.apply_chat_template([{"role": "system", "content": SYSTEM + BRIEF}, {"role": "user", "content": r["question"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in B]
        with open(O, "a") as f:
            for r, o in zip(B, llm.generate(pr, sp, use_tqdm=False)):
                S = [dict(text=c.text.strip(), n=len(c.token_ids), ok=c.finish_reason == "stop" and ok(r, extract_answer(c.text))) for c in o.outputs]
                tot += len(S); good += sum(s["ok"] for s in S); f.write(json.dumps(dict(r, samples=S), ensure_ascii=False) + "\n")
        print(f"{i+len(B)}/{len(R)} puzzles, {good}/{tot} correct, {(i+len(B))/(time.time()-t):.2f} puzzles/s", flush=True)
