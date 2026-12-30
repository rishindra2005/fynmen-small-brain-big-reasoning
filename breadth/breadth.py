"""breadth.py (runs on a GPU VM): the ORIGINAL Qwen3.5-2B solves puzzles from every short-answer Reasoning Gym task; the task's own checker marks each sample.
Writes /content/out/breadth.jsonl after every chunk: id, family, question, answer, samples[{text, n, ok}]."""
import json, os, random, re, sys, time; os.environ["MPLBACKEND"] = "agg"
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0"); PER, K = int(sys.argv[1]), int(sys.argv[2]); OUT = sys.argv[3] if len(sys.argv) > 3 else "/content/out"; os.makedirs(OUT, exist_ok=True); SH, NS = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (0, 1); FN = f"{OUT}/breadth{SH}.jsonl"
import reasoning_gym as rg; from reasoning_gym.factory import DATASETS
SYSTEM = ("You are an expert at logic and aptitude puzzles. Solve the puzzle step by step, "
          "concisely. Finish with a final line of the form 'ANSWER: <answer>'.")
def ext(t):
    m = re.findall(r"ANSWER[*_`]*\s*[:：]\s*(.+)", t, re.I); return (m[-1].strip().splitlines() or [""])[0].strip().strip("*`").strip() if m else ""
def main():
    rows, S, skipped = [], {}, []
    for n in sorted(DATASETS):
        if n == "composite": continue
        try:
            ds = rg.create_dataset(n, seed=424242, size=PER * 2); got = 0; seen = set()
            for i in range(len(ds)):
                e = ds[i]; a, q = str(e["answer"]), e["question"].strip()
                if got >= PER: break
                if e["answer"] is None or "\n" in a or not 0 < len(a) <= 48 or len(q) > 1600 or q in seen: continue
                seen.add(q); got += 1; rows.append(dict(id=f"rgb_{n}-{i}", family="rg_" + n, question=q, answer=a)); S[rows[-1]["id"]] = (ds, e)
            if not got: skipped.append(n)
        except Exception as x: skipped.append(f"{n}: {str(x)[:60]}")
    random.Random(0).shuffle(rows); rows = rows[SH::NS]; done = {json.loads(l)["id"] for l in open(FN)} if os.path.exists(FN) else set(); rows = [r for r in rows if r["id"] not in done]; fam = {r["family"] for r in rows}; print(len(rows), "puzzles left,", len(done), "done,", len(fam), "types; skipped", skipped, flush=True)
    from vllm import LLM, SamplingParams; from transformers import AutoTokenizer; M = os.environ.get("BASE_MODEL", "Qwen/Qwen3.5-2B"); tok = AutoTokenizer.from_pretrained(M)
    P = [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["question"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in rows]
    llm = LLM(model=M, dtype="float16", max_model_len=2304, gpu_memory_utilization=float(os.environ.get("MEM", ".9")), max_num_seqs=int(os.environ.get("SEQS", "160")), limit_mm_per_prompt={"image": 0, "video": 0}, generation_config="vllm", seed=0); t0 = time.time(); n = ok = solved = 0
    with open(FN, "a") as f:
        for b in range(0, len(rows), 160):
            for r, o in zip(rows[b:b + 160], llm.generate(P[b:b + 160], SamplingParams(n=K, temperature=.7, top_p=.95, max_tokens=900, seed=b), use_tqdm=False)):
                ds, e = S[r["id"]]; s = []
                for c in o.outputs:
                    a = ext(c.text)
                    try: good = bool(a) and c.finish_reason == "stop" and float(ds.score_answer(a, e)) >= .999
                    except Exception: good = False
                    s.append(dict(text=c.text, n=len(c.token_ids), ok=good))
                n += 1; ok += sum(x["ok"] for x in s); solved += any(x["ok"] for x in s); f.write(json.dumps(dict(r, samples=s), ensure_ascii=False) + "\n")
            f.flush(); print(f"{n}/{len(rows)} puzzles, solved {solved}, right samples {ok}, {(time.time()-t0)/60:.1f} min", flush=True)
    print(f"BREADTH DONE {SH}", flush=True)

if __name__ == "__main__": main()   # vLLM may start its engine with spawn, which imports this file again
