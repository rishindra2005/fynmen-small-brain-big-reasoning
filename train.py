"""LoRA SFT for Qwen3.5-2B (text part) on 1..N GPUs, launched with torchrun. Writes everything needed to see what happened.

out/logs/steps.jsonl        one row per optimiser step: loss, lr, grad norm, loss scale, tokens/s, loss per family
out/logs/val.jsonl          per family: loss, token accuracy, perfect-trace rate (every token is the argmax)
out/logs/uncertain.jsonl    lowest-probability target tokens on validation, with context (where the model slips)
out/logs/{train_config,run_summary}.json    config, data hash, hardware, GPU hours, weight hashes
out/adapter/                final LoRA;  out/ckpt-*/ intermediate LoRA
"""
import argparse, collections, glob, hashlib, json, math, os, platform, random, sys, time
import torch, torch.distributed as dist, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

SYSTEM = ("You are an expert at logic and aptitude puzzles. Solve the puzzle step by step, "
          "concisely. Finish with a final line of the form 'ANSWER: <answer>'.")
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
           "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"]  # attention, MLP and DeltaNet

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""): h.update(c)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser(); A = ap.add_argument
    A("--model", default="Qwen/Qwen3.5-2B"); A("--train", required=True); A("--val"); A("--out", required=True)
    A("--n", type=int, default=0); A("--epochs", type=float, default=1.0); A("--lr", type=float, default=2e-4)
    A("--rank", type=int, default=32); A("--alpha", type=int, default=32); A("--warmup", type=float, default=0.03)
    A("--step-seqs", type=int, default=24, help="sequences per optimiser step, all GPUs together")
    A("--mb-tokens", type=int, default=6144, help="padded tokens per micro-batch"); A("--max-len", type=int, default=1536)
    A("--jepa", type=float, default=0.0, help="weight of the LLM-JEPA loss"); A("--jepa-p", type=float, default=0.5); A("--jepa-mode", default="nce", choices=["cos", "nce"])
    A("--val-every", type=int, default=150); A("--save-every", type=int, default=300)
    A("--time-limit", type=float, default=11.0, help="hours; the lr schedule is shortened to fit")
    A("--seed", type=int, default=0); A("--init-adapter")
    a = ap.parse_args(); t_start = time.time()
    dist.init_process_group("nccl"); rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ["LOCAL_RANK"]); torch.cuda.set_device(local); dev = torch.device("cuda", local)
    torch.manual_seed(a.seed); logs = os.path.join(a.out, "logs"); os.makedirs(logs, exist_ok=True)
    def say(*x):
        if rank == 0: print(f"[{(time.time()-t_start)/60:6.1f}m]", *x, flush=True)
    def log(name, row):
        if rank == 0:
            with open(os.path.join(logs, name), "a") as f: f.write(json.dumps(row, ensure_ascii=False) + "\n")

    import transformers, peft
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM
    tok = AutoTokenizer.from_pretrained(a.model); eos = "<|im_end|>"
    model = Qwen3_5ForCausalLM.from_pretrained(a.model, dtype=torch.float16).to(dev)
    model.config.use_cache = False
    n_base = sum(p.numel() for p in model.parameters()); assert n_base <= 2_000_000_000, n_base
    if a.init_adapter: model = peft.PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
    else: model = peft.get_peft_model(model, peft.LoraConfig(r=a.rank, lora_alpha=a.alpha, target_modules=TARGETS, task_type="CAUSAL_LM"))
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params: p.data = p.data.float(); dist.broadcast(p.data, 0)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads(); model.train()
    inner = model.get_base_model(); body, head = inner.model, inner.lm_head
    say(f"base params {n_base:,}  LoRA params {sum(p.numel() for p in params):,}  world {world}  {torch.cuda.get_device_name(local)}")

    def encode(r):
        p = tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["question"]}],
                                    tokenize=False, add_generation_prompt=True, enable_thinking=False)
        pi = tok(p, add_special_tokens=False).input_ids; ai = tok(r["solution"].strip() + eos, add_special_tokens=False).input_ids
        return dict(ids=pi + ai, np=len(pi), fam=r["family"], id=r["id"], w=float(r.get("weight", 1.0)))
    def load(p, n=0):
        R = [json.loads(l) for l in open(p)]
        if n: random.Random(a.seed).shuffle(R); R = R[:n]
        E = [encode(r) for r in R]; K = [e for e in E if len(e["ids"]) <= a.max_len]
        say(f"{p}: {len(R)} rows, {len(E)-len(K)} dropped as too long, {sum(len(e['ids'])-e['np'] for e in K):,} target tokens"); return K
    train = load(a.train, a.n); val = load(a.val) if a.val else []

    def pack(E):  # micro-batches of similar length under the padded-token budget
        out, cur = [], []
        for e in sorted(E, key=lambda e: len(e["ids"])):
            if cur and (len(cur) + 1) * len(e["ids"]) > a.mb_tokens: out.append(cur); cur = []
            cur.append(e)
        return out + ([cur] if cur else [])
    def tensors(B):
        m = max(len(e["ids"]) for e in B); ids = torch.full((len(B), m), tok.pad_token_id); att = torch.zeros(len(B), m, dtype=torch.long)
        lab = torch.full((len(B), m), -100)
        for i, e in enumerate(B):
            n = len(e["ids"]); ids[i, :n] = torch.tensor(e["ids"]); att[i, :n] = 1; lab[i, e["np"]:n] = ids[i, e["np"]:n]
        return ids.to(dev), att.to(dev), lab.to(dev)
    def ce(h, y): return F.cross_entropy(head(h).float(), y, reduction="none")
    def token_losses(B):
        ids, att, lab = tensors(B); h = body(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
        row, col = torch.nonzero(lab[:, 1:] != -100, as_tuple=True); hs, y = h[row, col], lab[row, col + 1]
        L = torch.cat([checkpoint(ce, hs[i:i+1024], y[i:i+1024], use_reentrant=False) for i in range(0, len(y), 1024)])
        return L, row, h
    def jepa_loss(B, h):  # question view (already computed) against a separate pass over the solution alone
        q = h[torch.arange(len(B)), torch.tensor([e["np"] - 1 for e in B])]
        S = [dict(ids=e["ids"][e["np"]:], np=0) for e in B]; ids, att, _ = tensors(S)
        s = body(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[torch.arange(len(B)), att.sum(1) - 1]
        if a.jepa_mode == "cos": return (1 - F.cosine_similarity(q.float(), s.float(), dim=-1)).sum()
        # "nce": each question must be closest to its OWN solution among those in the micro-batch. If all vectors become equal the loss is log(B), so collapse is penalised.
        if len(B) < 2: return (q.float() * 0).sum()
        with torch.autocast("cuda", enabled=False):
            z = F.normalize(q.float(), dim=-1) @ F.normalize(s.float(), dim=-1).T / 0.05; t = torch.arange(len(B), device=z.device)
            return 0.5 * (F.cross_entropy(z, t, reduction="sum") + F.cross_entropy(z.T, t, reduction="sum"))

    @torch.no_grad()
    def validate(step):
        if not val: return
        model.eval(); mine = pack(val)[rank::world]; got = []; low = []
        for B in mine:
            with torch.autocast("cuda", torch.float16):
                ids, att, lab = tensors(B); h = body(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
                for i, e in enumerate(B):
                    lg = head(h[i, e["np"]-1:len(e["ids"])-1]).float(); y = ids[i, e["np"]:len(e["ids"])]
                    lp = lg.log_softmax(-1).gather(1, y[:, None])[:, 0]; hit = lg.argmax(-1) == y
                    got.append((e["fam"], -lp.sum().item(), len(y), hit.sum().item(), bool(hit.all())))
                    j = int(lp.argmin()); low.append(dict(step=step, id=e["id"], fam=e["fam"], pos=j, n=len(y), p=round(float(lp[j].exp()), 4),
                        target=tok.decode([y[j]]), model=tok.decode([lg[j].argmax()]), before=tok.decode(y[max(0, j-25):j])))
        allg = [None] * world; dist.all_gather_object(allg, (got, low)); model.train()
        if rank: return
        g = collections.defaultdict(list); [g[x[0]].append(x) for G, _ in allg for x in G]
        fam = {f: dict(loss=round(sum(x[1] for x in v)/sum(x[2] for x in v), 4), tok_acc=round(sum(x[3] for x in v)/sum(x[2] for x in v), 4),
                       perfect=round(sum(x[4] for x in v)/len(v), 3), n=len(v)) for f, v in sorted(g.items())}
        m = {k: round(sum(v[k] for v in fam.values())/len(fam), 4) for k in ("loss", "tok_acc", "perfect")}
        log("val.jsonl", dict(step=step, macro=m, fam=fam)); say(f"VAL step {step} {m} | perfect:", {f: v["perfect"] for f, v in fam.items()})
        for r in sorted((x for _, l in allg for x in l), key=lambda r: r["p"])[:150]: log("uncertain.jsonl", r)
    def save(name):
        if rank == 0: model.save_pretrained(os.path.join(a.out, name))

    steps_per_epoch = len(train) // a.step_seqs; total = int(steps_per_epoch * a.epochs)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.999)); scale, good, order = 2.0**9, 0, []
    say(f"{total} steps planned"); validate(0); step = done_tok = 0; ema = {}; t_train = time.time(); planned = total; skipped = 0
    rng = random.Random(a.seed)
    while step < total:
        if len(order) < a.step_seqs: o = list(range(len(train))); rng.shuffle(o); order += o
        S = [train[i] for i in order[:a.step_seqs]]; order = order[a.step_seqs:]
        MB = sorted(pack(S), key=lambda B: -len(B) * max(len(e["ids"]) for e in B)); load_ = [0] * world; mine = []
        for B in MB:  # give each micro-batch to the least loaded GPU
            k = load_.index(min(load_)); load_[k] += len(B) * max(len(e["ids"]) for e in B)
            if k == rank: mine.append(B)
        nt = sum(len(e["ids"]) - e["np"] for e in S); use_j = a.jepa > 0 and rng.random() < a.jepa_p
        lr = a.lr * min(1, (step + 1) / max(1, a.warmup * total)) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / total)))
        for g in opt.param_groups: g["lr"] = lr
        st = torch.zeros(3, device=dev); fl = []
        for B in mine:
            with torch.autocast("cuda", torch.float16):
                L, row, h = token_losses(B); w = torch.tensor([e["w"] for e in B], device=dev)[row]; loss = (L * w).sum() / nt
                st[0] += L.detach().sum()
                if use_j: j = jepa_loss(B, h) / len(S); loss = loss + a.jepa * j; st[1] += j.detach()
            (loss * scale).backward()
            per = torch.zeros(len(B), device=dev).index_add_(0, row, L.detach()).tolist()
            fl += [(e["fam"], x / (len(e["ids"]) - e["np"])) for e, x in zip(B, per)]
        for p in params:
            if p.grad is None: p.grad = torch.zeros_like(p)
        flat = torch.cat([p.grad.view(-1) for p in params]); dist.all_reduce(flat); dist.all_reduce(st); flat /= scale; gn = flat.norm().item()
        if math.isfinite(gn):
            flat *= min(1.0, 1.0 / (gn + 1e-6)); i = 0
            for p in params: n = p.numel(); p.grad.copy_(flat[i:i+n].view_as(p)); i += n
            opt.step(); good += 1
            if good % 400 == 0: scale = min(scale * 2, 2.0**16)
        else: scale = max(scale / 2, 1.0); skipped += 1
        opt.zero_grad(set_to_none=True); step += 1; done_tok += nt
        allf = [None] * world; dist.all_gather_object(allf, fl); fd = collections.defaultdict(list); [fd[f].append(x) for l in allf for f, x in l]
        for f, v in fd.items(): m = sum(v)/len(v); ema[f] = m if f not in ema else 0.9*ema[f] + 0.1*m
        el = time.time() - t_train
        log("steps.jsonl", dict(step=step, loss=round(st[0].item()/nt, 4), jepa=round(st[1].item(), 4) if use_j else None, lr=lr, grad_norm=gn if math.isfinite(gn) else None,
            scale=scale, skipped=skipped, tok_s=round(done_tok/el), min=round(el/60, 2), fam={f: round(sum(v)/len(v), 4) for f, v in fd.items()}))
        if step % 10 == 0 or step < 4:
            say(f"step {step}/{total} loss {st[0].item()/nt:.4f} gn {gn:.2f} lr {lr:.2e} scale {scale:.0f} skip {skipped} {done_tok/el:.0f} tok/s eta {((time.time()-t_steady)/(step-3) if step > 3 else el/step)*(total-step)/60:.0f}m mem {torch.cuda.max_memory_allocated()/2**30:.1f}G")
        if step == 3: t_steady = time.time()  # the first steps include a one-off kernel compile (~8 min on T4)
        if step in (20, 100):  # agree on a step count that fits the time limit
            fit = torch.tensor([int((a.time_limit*3600 - (t_train - t_start) - el) * 0.93 / ((time.time() - t_steady) / (step - 3))) + step], device=dev); dist.broadcast(fit, 0)
            if fit.item() < total: total = fit.item(); say(f"time limit: schedule shortened to {total} steps")
        if skipped > 60: raise SystemExit("too many non-finite steps")
        if step % a.val_every == 0 and step < total: validate(step)
        if step % a.save_every == 0 and step < total: save(f"ckpt-{step}")
    validate(step); save("adapter")
    if rank == 0:
        W = {os.path.relpath(p, a.out): sha(p) for p in glob.glob(a.out + "/**/*.safetensors", recursive=True)}; wall = time.time() - t_start
        json.dump(dict(command=" ".join(sys.argv), args=vars(a), targets=TARGETS, base_model=a.model, data_sha256={p: sha(p) for p in (a.train, a.val) if p},
            versions=dict(python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__, peft=peft.__version__)), open(logs + "/train_config.json", "w"), indent=1)
        json.dump(dict(gpus=[torch.cuda.get_device_name(i) for i in range(world)], wall_seconds=round(wall), gpu_hours=round(wall/3600*world, 2), global_steps=step,
            planned_steps=planned, skipped_steps=skipped, target_tokens=done_tok, weight_sha256=W), open(logs + "/run_summary.json", "w"), indent=1)
        say("DONE", json.dumps(W))
    dist.barrier(); dist.destroy_process_group()

if __name__ == "__main__": main()
