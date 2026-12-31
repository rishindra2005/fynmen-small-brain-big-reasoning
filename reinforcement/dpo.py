"""DPO for the LoRA adapter of Qwen3.5-2B (text part), 1..N GPUs with torchrun. Reference = the starting adapter. loss = -log sigmoid(beta * (margin - reference margin)) + sft * NLL per token of the right answer.
out/adapter final LoRA, out/logs/{dpo_steps,dpo_val}.jsonl, dpo_config.json"""
import argparse, glob, json, math, os, random, sys, time
import torch, torch.distributed as dist, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from train import SYSTEM, TARGETS, sha
def main():
    ap = argparse.ArgumentParser(); A = ap.add_argument; A("--model", default="Qwen/Qwen3.5-2B"); A("--pairs", required=True); A("--val", required=True); A("--out", required=True); A("--init-adapter")
    A("--beta", type=float, default=0.1); A("--sft", type=float, default=0.2); A("--lr", type=float, default=3e-5); A("--step-pairs", type=int, default=16); A("--mb-tokens", type=int, default=6144); A("--max-len", type=int, default=1536)
    A("--time-limit", type=float, default=1.6, help="hours, everything included"); A("--save-every", type=int, default=25); A("--control", help="json file read before every step: lr, beta, sft, state=run|pause|stop, hours, save_now, test_now, rollback=ckpt name"); A("--seed", type=int, default=0); a = ap.parse_args(); t0 = time.time()
    cuda = torch.cuda.is_available(); dist.init_process_group("nccl" if cuda else "gloo"); rank, world = dist.get_rank(), dist.get_world_size(); dev = torch.device("cuda", int(os.environ["LOCAL_RANK"])) if cuda else torch.device("cpu")
    if cuda: torch.cuda.set_device(dev)
    torch.manual_seed(a.seed); logs = a.out + "/logs"; os.makedirs(logs, exist_ok=True); say = lambda *x: rank == 0 and print(f"[{(time.time()-t0)/60:6.1f}m]", *x, flush=True)
    def log(n, r):
        if rank == 0: open(f"{logs}/{n}", "a").write(json.dumps(r) + "\n")
    import transformers, peft; from transformers import AutoTokenizer, Qwen3_5ForCausalLM
    tok = AutoTokenizer.from_pretrained(a.model); model = Qwen3_5ForCausalLM.from_pretrained(a.model, dtype=torch.float16 if cuda else torch.float32).to(dev); model.config.use_cache = False
    model = peft.PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True) if a.init_adapter else peft.get_peft_model(model, peft.LoraConfig(r=32, lora_alpha=32, target_modules=TARGETS, task_type="CAUSAL_LM"))
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params: p.data = p.data.float(); dist.broadcast(p.data, 0)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads(); model.train(); inner = model.get_base_model(); body, head = inner.model, inner.lm_head
    def enc(r):
        p = tok(tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["question"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False).input_ids
        t = lambda s, end: tok(s + ("<|im_end|>" if end else ""), add_special_tokens=False).input_ids   # an answer that ran out of space has no end token
        return dict(np=len(p), c=p + t(r["chosen"], True), r=p + t(r["rejected"], r["rejected_finished"]), fin=r["rejected_finished"], id=r["id"])
    def load(p): R = [enc(json.loads(l)) for l in open(p)]; K = [e for e in R if max(len(e["c"]), len(e["r"])) <= a.max_len]; say(p, len(R), "pairs,", len(R) - len(K), "dropped as too long"); return K
    train, val = load(a.pairs), load(a.val); L_ = lambda e: max(len(e["c"]), len(e["r"]))
    def pack(E):
        out, cur = [], []
        for e in sorted(E, key=L_):
            if cur and 2 * (len(cur) + 1) * L_(e) > a.mb_tokens: out.append(cur); cur = []
            cur.append(e)
        return out + ([cur] if cur else [])
    def lps(B):   # summed log-probability of each answer: right ones first, then wrong ones
        S = [(e["c"], e["np"]) for e in B] + [(e["r"], e["np"]) for e in B]; m = max(len(s) for s, _ in S); ids = torch.full((len(S), m), tok.pad_token_id); att = torch.zeros(len(S), m, dtype=torch.long); lab = torch.full((len(S), m), -100)
        for i, (s, n) in enumerate(S): ids[i, :len(s)] = torch.tensor(s); att[i, :len(s)] = 1; lab[i, n:len(s)] = ids[i, n:len(s)]
        ids, att, lab = ids.to(dev), att.to(dev), lab.to(dev)
        with torch.autocast(dev.type, torch.float16, enabled=cuda):
            h = body(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state; row, col = torch.nonzero(lab[:, 1:] != -100, as_tuple=True); hs, y = h[row, col], lab[row, col + 1]
            f = lambda x, z: F.cross_entropy(head(x).float(), z, reduction="none"); L = torch.cat([checkpoint(f, hs[i:i+1024], y[i:i+1024], use_reentrant=False) for i in range(0, len(y), 1024)])
        s = -torch.zeros(len(S), device=dev).index_add_(0, row, L.float()); return s[:len(B)], s[len(B):]
    def split(MB):   # each micro-batch to the least loaded GPU
        load_, mine = [0] * world, []
        for B in sorted(MB, key=lambda B: -len(B) * max(map(L_, B))): k = load_.index(min(load_)); load_[k] += len(B) * max(map(L_, B)); k == rank and mine.append(B)
        return mine
    @torch.no_grad()
    def reference(E):
        got = {}
        for B in split(pack(E)): c, r = lps(B); got.update({e["id"]: (x, y) for e, x, y in zip(B, c.tolist(), r.tolist())})
        allg = [None] * world; dist.all_gather_object(allg, got); [g.update(x) for g in [got] for x in allg]
        for e in E: e["ref"] = got[e["id"]]
    def losses(B):
        c, r = lps(B); R = torch.tensor([e["ref"] for e in B], device=dev); m = (c - r) - (R[:, 0] - R[:, 1]); n = torch.tensor([len(e["c"]) - e["np"] for e in B], device=dev); return -F.logsigmoid(a.beta * m), -c / n, m, c - R[:, 0]
    @torch.no_grad()
    def validate(step):
        s = torch.zeros(5, device=dev)
        for B in split(pack(val)): d, n, m, dc = losses(B); s += torch.stack([d.sum(), n.sum(), (m > 0).float().sum(), dc.sum(), torch.tensor(float(len(B)), device=dev)])
        dist.all_reduce(s); r = dict(step=step, dpo=round((s[0]/s[4]).item(), 4), nll=round((s[1]/s[4]).item(), 4), improved=round((s[2]/s[4]).item(), 3), right_logp_change=round((s[3]/s[4]).item(), 2)); log("dpo_val.jsonl", r); say("VAL", r)
    seen = {}
    def control():   # rank 0 reads the file, all ranks get the same values
        c = [None]
        if rank == 0 and a.control:
            try: c = [json.load(open(a.control))]
            except (OSError, ValueError): pass
        dist.broadcast_object_list(c, 0); c = c[0] or {}
        for k in ("lr", "beta", "sft"):
            if k in c and float(c[k]) != getattr(a, k): say("knob", k, getattr(a, k), "->", c[k]); setattr(a, k, float(c[k]))
        if "hours" in c: a.time_limit = float(c["hours"])
        return c
    def once(c, k):   # a one-off command runs once per value
        if c.get(k) in (None, 0, False) or seen.get(k) == c[k]: return False
        seen[k] = c[k]; return True
    say("reference pass"); reference(val); reference(train); say("reference done"); total = planned = len(train) // a.step_pairs; order = random.Random(a.seed).sample(range(len(train)), len(train))
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0); scale, skipped, step, t1 = 2.0**5 if cuda else 1.0, 0, 0, None; validate(0)
    while step < total:
        c = control()
        while c.get("state") == "pause": time.sleep(5); c = control()
        if c.get("state") == "stop" or (time.time() - t0) / 3600 > a.time_limit - .04: say("stopping at step", step); break
        if once(c, "test_now"): validate(step)
        if once(c, "save_now") and rank == 0: model.save_pretrained(f"{a.out}/ckpt-{step}")
        if once(c, "rollback"):
            from safetensors.torch import load_file; from peft import set_peft_model_state_dict
            set_peft_model_state_dict(model, load_file(f"{a.out}/{c['rollback']}/adapter_model.safetensors")); opt.state.clear(); say("rolled back to", c["rollback"]); validate(step)
        S = [train[i] for i in order[step*a.step_pairs:(step+1)*a.step_pairs]]; lr = a.lr * min(1, (step + 1) / max(1, .08 * total)) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / total))); st = torch.zeros(4, device=dev)
        for g in opt.param_groups: g["lr"] = lr
        for B in split(pack(S)):
            d, n, m, dc = losses(B); (((d + a.sft * n).sum() / len(S)) * scale).backward(); st += torch.stack([d.sum(), n.sum(), (m > 0).float().sum(), dc.sum()]).detach() / len(S)
        for p in params:
            if p.grad is None: p.grad = torch.zeros_like(p)
        flat = torch.cat([p.grad.view(-1) for p in params]); dist.all_reduce(flat); dist.all_reduce(st); flat /= scale; gn = flat.norm().item()
        if math.isfinite(gn):
            flat *= min(1.0, 1.0 / (gn + 1e-6)); i = 0
            for p in params: k = p.numel(); p.grad.copy_(flat[i:i+k].view_as(p)); i += k
            opt.step()
        else: scale = max(scale / 2, 1.0); skipped += 1; say("ALARM non-finite gradient, step skipped")
        opt.zero_grad(set_to_none=True); step += 1; log("dpo_steps.jsonl", dict(step=step, dpo=round(st[0].item(), 4), nll=round(st[1].item(), 4), improved=round(st[2].item(), 3), right_logp_change=round(st[3].item(), 2), grad_norm=gn if math.isfinite(gn) else None, lr=lr, skipped=skipped, min=round((time.time()-t0)/60, 2)))
        if step == 2: t1 = time.time()
        if step == 12 or step == 40:
            fit = torch.tensor([step + int((a.time_limit * 3600 - (time.time() - t0) - 240) * .93 / ((time.time() - t1) / (step - 2)))], device=dev); dist.broadcast(fit, 0)
            if fit.item() < total: total = max(step, fit.item()); say("time limit: shortened to", total, "steps")
        if step % 10 == 0 or step < 4: say(f"step {step}/{total} dpo {st[0].item():.4f} nll {st[1].item():.4f} improved {st[2].item():.2f} right {st[3].item():+.1f} gn {gn:.2f} skip {skipped}")
        if st[3].item() < -60: say("ALARM right answers are losing probability fast:", round(st[3].item(), 1))
        if skipped > 30: raise SystemExit("too many non-finite steps")
        if step % a.save_every == 0 and step < total:
            validate(step)
            if rank == 0: model.save_pretrained(f"{a.out}/ckpt-{step}")
    validate(step)
    if rank == 0:
        model.save_pretrained(a.out + "/adapter"); json.dump(dict(command=" ".join(sys.argv), args=vars(a), steps=step, planned=planned, skipped=skipped, minutes=round((time.time()-t0)/60, 1), data_sha256={p: sha(p) for p in (a.pairs, a.val)}, weight_sha256={p: sha(p) for p in glob.glob(a.out + "/**/*.safetensors", recursive=True)}, versions=dict(torch=torch.__version__, transformers=transformers.__version__, peft=peft.__version__)), open(logs + "/dpo_config.json", "w"), indent=1); say("DONE")
    dist.barrier(); dist.destroy_process_group()
if __name__ == "__main__": main()
