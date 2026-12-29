"""probe.py MODEL_DIR FAILURES.jsonl OUT.jsonl [--n 8] [--device cpu]
Error analysis for wrong answers. For each generated solution:
  1. re-score it and find the shaky tokens (lowest margin between the chosen token and the runner-up);
  2. at the shakiest one, trace backwards: gradient x input of (chosen - runner-up) logit, summed per word of the prompt and of the trace so far.
Shows WHERE a trace went wrong and WHICH words pushed it there. Attribution is a hint, not proof."""
import argparse, json, random, sys, torch, os
from transformers import AutoTokenizer, Qwen3_5ForCausalLM
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from solve import SYSTEM
ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("fails"); ap.add_argument("out"); ap.add_argument("--n", type=int, default=8); ap.add_argument("--device", default="cpu"); ap.add_argument("--max-gen", type=int, default=260); a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model); m = Qwen3_5ForCausalLM.from_pretrained(a.model, dtype=torch.float32 if a.device == "cpu" else torch.bfloat16).to(a.device).eval(); m.requires_grad_(False)
F = [f for f in map(json.loads, open(a.fails)) if f["n"] <= a.max_gen and len(f["question"]) < 900]; random.Random(0).shuffle(F); by = {}
[by.setdefault(f["id"].split("-")[1] if f["id"].startswith("ev-") else f["id"].split("-")[0], f) for f in F]; F = list(by.values())[:a.n]; E = m.get_input_embeddings()
def words(ids, s):  # merge sub-tokens into words
    out = []
    for i, x in zip(ids, s):
        t = tok.decode([i])
        if out and not t[:1].isspace() and t[:1].isalnum() and out[-1][0][-1:].isalnum(): out[-1][0] += t; out[-1][1] += x
        else: out.append([t, x])
    return [(w.strip(), round(x, 3)) for w, x in out if w.strip()]
with open(a.out, "w") as w:
    for f in F:
        P = tok(tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": f["question"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False).input_ids
        G = tok(f["text"], add_special_tokens=False).input_ids; ids = torch.tensor([P + G], device=a.device)
        with torch.no_grad(): L = m(ids).logits[0, len(P)-1:-1].float()
        lp = L.log_softmax(-1); t2 = lp.topk(2, -1); mine = lp.gather(1, ids[0, len(P):, None])[:, 0]; other = torch.where(t2.indices[:, 0] == ids[0, len(P):], t2.indices[:, 1], t2.indices[:, 0]); marg = mine - lp.gather(1, other[:, None])[:, 0]
        last = next((i for i in range(len(G)) if "ANSWER" in tok.decode(G[i:i+4])), len(G)); shaky = [int(i) for i in marg[:max(1, last)].argsort()[:5]]; k = shaky[0]; pos = len(P) + k
        e = E(ids[:, :pos]).detach().requires_grad_(True); lg = m(inputs_embeds=e).logits[0, -1]; (lg[ids[0, pos]] - lg[other[k]]).backward(); s = (e.grad * e)[0].sum(-1).detach().float(); s = (s / s.abs().sum()).tolist()
        q0 = next(i for i in range(len(P)) if tok.decode(P[i:]).startswith(f["question"][:12])); Q, R = words(P[q0:], s[q0:len(P)]), words(G[:k], s[len(P):]); top = lambda W: sorted(W, key=lambda x: -abs(x[1]))[:8]
        r = dict(id=f["id"], gold=f["gold"], got=f["got"], shaky=[dict(at=tok.decode(G[max(0, i-14):i]), chose=tok.decode([G[i]]), runner_up=tok.decode([int(other[i])]), p=round(float(mine[i].exp()), 3), margin=round(float(marg[i]), 2)) for i in shaky[:3]],
                 question_words=top(Q), trace_words=top(R), share_on_question=round(sum(abs(x) for x in s[q0:len(P)]), 2), mean_p=round(float(mine.exp().mean()), 3))
        w.write(json.dumps(r, ensure_ascii=False) + "\n"); w.flush(); z = r["shaky"][0]
        print(f"{r['id']} gold {r['gold']} got {r['got']}\n   shaky: ...{z['at'][-60:]!r} -> {z['chose']!r} (p={z['p']}) vs {z['runner_up']!r}\n   question words: {r['question_words'][:6]}\n   trace words: {r['trace_words'][:5]}", flush=True)
