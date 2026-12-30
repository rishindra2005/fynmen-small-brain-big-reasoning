"""rft.py: the TUNED model (stage-1 adapter) tries each new puzzle of the weak families 5 times; the kit's own checker marks every try. Appends to /content/out/rft.jsonl, resumes."""
import json, os, sys, time; sys.path.insert(0, os.environ.get("KIT", "/content")); os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
SYSTEM = ("You are an expert at logic and aptitude puzzles. Solve the puzzle step by step, "
          "concisely. Finish with a final line of the form 'ANSWER: <answer>'.")
def main():
    from evaluate import extract_answer, normalize_answer; from vllm import LLM, SamplingParams; from transformers import AutoTokenizer
    M = os.environ.get("BASE_MODEL", "/content/merged/base"); FN = os.environ.get("OUT", "/content/out") + "/rft.jsonl"; rows = [json.loads(l) for l in open(os.environ.get("QFILE", "/content/rft_q.jsonl"))]; done = {json.loads(l)["id"] for l in open(FN)} if os.path.exists(FN) else set(); rows = [r for r in rows if r["id"] not in done]; print(len(rows), "puzzles left", flush=True)
    tok = AutoTokenizer.from_pretrained(M); P = [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["question"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in rows]
    llm = LLM(model=M, dtype=os.environ.get("DT", "float16"), max_model_len=2304, gpu_memory_utilization=float(os.environ.get("MEM", ".88")), max_num_seqs=int(os.environ.get("SEQS", "160")), generation_config="vllm", seed=0); t0 = time.time(); n = ok = some = 0
    with open(FN, "a") as f:
        for b in range(0, len(rows), 250):
            for r, o in zip(rows[b:b + 250], llm.generate(P[b:b + 250], SamplingParams(n=5, temperature=.8, top_p=.95, max_tokens=900, seed=b), use_tqdm=False)):
                g = normalize_answer(r["answer"], r["answer_type"]); s = []
                for c in o.outputs:
                    try: good = c.finish_reason == "stop" and normalize_answer(extract_answer(c.text.rstrip()), r["answer_type"]) == g != ""
                    except Exception: good = False
                    s.append(dict(text=c.text, n=len(c.token_ids), ok=good))
                k = sum(x["ok"] for x in s); n += 1; ok += k; some += 0 < k < 5; f.write(json.dumps(dict(r, samples=s), ensure_ascii=False) + "\n")
            f.flush(); print(f"{n}/{len(rows)} puzzles, right {ok/n/5:.3f}, sometimes right {some}, {(time.time()-t0)/60:.1f} min", flush=True)
    print("RFT DONE", flush=True)
if __name__ == "__main__": main()
