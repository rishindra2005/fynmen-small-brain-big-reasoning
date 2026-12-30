"""votes.py: on puzzles where the tuned answers disagree (fresh set + old set), collect 6 more tuned, 6 more original answers and 4 'compare the candidates' answers of the original model. Generation only; votes_report.py scores."""
import json, os; import pool0 as P0
from vllm import LLM, SamplingParams; from vllm.lora.request import LoRARequest; from transformers import AutoTokenizer
from solve import key, unanimous, SYSTEM
W = "../freeze/duo"; tok = AutoTokenizer.from_pretrained(W + "/base"); rows = []
for name in ("fresh", "old"):
    r, E = P0.sets[name]; T, O = P0.load(r)
    for e in E:
        if not unanimous(T[e["id"]][:3]): rows.append((name, e, T[e["id"]][:3] + O[e["id"]]))
print(len(rows), "disagreements", flush=True)
def ids(u): return dict(prompt_token_ids=tok(tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": u}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False).input_ids)
def cand(g):
    s = {}; [s.setdefault(key(x[0]), x[0]) for x in g if x[0]]; return sorted(s.values())
Q = [ids(e["question"]) for _, e, _ in rows]; C = [ids(e["question"] + "\n\nDifferent people gave these answers: " + "; ".join(cand(g)) + ". At most one is right. Work the puzzle out yourself, check which answer fits every condition, and give the right one.") for _, e, g in rows]
llm = LLM(model=W + "/base", dtype="bfloat16", max_model_len=2700, gpu_memory_utilization=.8, max_num_seqs=96, generation_config="vllm", enable_prefix_caching=False, seed=0, enable_lora=True, max_lora_rank=32, max_loras=1); L = LoRARequest("p", 1, os.path.abspath(W + "/adapter")); import collections; G = "runs/votes/gen.jsonl"; have = [m for m, n in collections.Counter(json.loads(l)["model"] for l in open(G)).items() if n == len(rows)] if os.path.exists(G) else []; print("have", have, flush=True); f = open(G, "a")
for m, X, req, n in (("tuned", Q, L, 6), ("original", Q, None, 6), ("compare", C, None, 4)):
    if m in have: continue
    o = llm.generate(X, SamplingParams(n=n, temperature=.6, top_p=.95, max_tokens=1024, seed=77, stop_token_ids=[tok.convert_tokens_to_ids("<|im_end|>")]), use_tqdm=False, lora_request=req)
    for (name, e, g), z in zip(rows, o): f.write(json.dumps(dict(set=name, id=e["id"], model=m, out=[(c.text, len(c.token_ids)) for c in z.outputs]), ensure_ascii=False) + "\n")
    f.flush(); print("done", m, flush=True)
print("VOTES DONE", flush=True)
