"""prompts.py: greedy comparison of system prompts, one model load. 10 never-trained types + half of the seen/harder puzzles."""
import json, os, sys, time, collections
import solve_single as solve; from solve_single import extract_answer, key, SYSTEM
from vllm import LLM, SamplingParams; from transformers import AutoTokenizer
W = sys.argv[1]; FIN = "Finish with a final line of the form 'ANSWER: <answer>'."
PR = {"current": SYSTEM,
 "careful": "You are an expert at logic and aptitude puzzles. First note exactly what the question asks; it may differ from puzzles you have seen. Then solve it step by step, writing the complete current state after every step. " + FIN,
 "append": SYSTEM + " If the puzzle is of an unfamiliar kind, do not force a known method on it: follow its rules literally, one event at a time, and write down the state after each one.",
 "plain": "Solve the puzzle. Think step by step. " + FIN,
 "none": None}
E = [e for e in map(json.loads, open("data/novel.jsonl")) if e["family"] not in ("x_letter_pos", "x_handshakes")] + [e for i, e in enumerate(x for x in map(json.loads, open("data/eval2.jsonl")) if x["split"] != "unseen") if i % 2 == 0]
tok = AutoTokenizer.from_pretrained(W + "/base"); llm = LLM(model=W + "/base", dtype="bfloat16", max_model_len=2300, gpu_memory_utilization=.82, max_num_seqs=96, generation_config="vllm", enable_prefix_caching=False, seed=0); out = open("runs/prompts.jsonl", "w")
for n, s in PR.items():
    t = time.time(); msg = lambda q: ([dict(role="system", content=s)] if s else []) + [dict(role="user", content=q if s else q + "\n\nReason step by step, then finish with a line 'ANSWER: <answer>'.")]
    P = [dict(prompt_token_ids=tok(tok.apply_chat_template(msg(e["question"]), tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False).input_ids) for e in E]
    O = llm.generate(P, SamplingParams(temperature=0, max_tokens=1024, stop_token_ids=[tok.convert_tokens_to_ids("<|im_end|>")]), use_tqdm=False); f = collections.defaultdict(list); tk = 0
    for e, o in zip(E, O): x = o.outputs[0]; ok = key(extract_answer(x.text)) == key(e["answer"]); f[e["split"], e["family"]].append(ok); tk += len(x.token_ids); out.write(json.dumps(dict(p=n, id=e["id"], ok=ok, n=len(x.token_ids), text=x.text)) + "\n")
    m = collections.defaultdict(list); [m[k[0]].append(sum(v) / len(v)) for k, v in f.items()]; m = {k: sum(v) / len(v) for k, v in m.items()}
    print(f"PROMPT {n:8} seen {m['seen']:.3f} harder {m['harder']:.3f} new {m['unseen']:.3f} combined {m['seen']**.3*m['harder']**.3*m['unseen']**.4:.3f} tokens {tk/len(E):.0f} {time.time()-t:.0f}s", {k[1][2:]: sum(v) for k, v in f.items() if k[0] == "unseen"}, flush=True); out.flush()
