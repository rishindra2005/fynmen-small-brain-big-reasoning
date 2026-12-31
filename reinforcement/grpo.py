"""Small, fully steerable GRPO for one GPU. Everything is a file; stop, test and continue at any point.
  grpo.py loop RUN   repeats: draw puzzles -> roll (vLLM writes answers) -> score -> train (few updates) -> save it-NNN -> now and then test
  grpo.py show RUN   the monitors;   grpo.py set RUN key=value ...   change a knob while it runs (control.json, read before every phase and every update)
  state=run|pause|stop (pause frees the GPU)   test_now=1   rollback=N (continue from it-N with fresh optimiser)
Ideas taken from Xiaomi's MiMo reports: drop groups where all answers are right or all wrong, keep solved puzzles in an easy pool drawn 10% of the time, upper clip wider than lower, no KL term, reward = right or not only,
watch pass-rate extremes, clip share, KL, entropy, gradient size, generator/trainer mismatch and broken-output rate; never train on broken outputs; go back to the last good checkpoint when a test drops."""
import collections, json, math, os, random, shutil, signal, subprocess, sys, time
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, H + "/..", H + "/../../submission"]; sys.dont_write_bytecode = True
KNOBS = dict(state="run", puzzles=48, samples=8, temperature=1.0, max_new=1024, updates=4, lr=2e-5, clip_low=0.2, clip_high=0.28, easy_share=0.1, sft=0.1, mb_tokens=6144, kl_stop=0.05, grad_clip=1.0, overlap=1,
             test_every=5, test_drop=0.05, broken_max=0.03, save_keep=1, hours=9.0, test_now=0, rollback=None, seed=0)
J = lambda p: [json.loads(l) for l in open(p)]
def knobs(R): 
    for _ in range(5):
        try: return {**KNOBS, **json.load(open(R + "/control.json"))}
        except (ValueError, FileNotFoundError): time.sleep(.2)
    return dict(KNOBS)
def setk(R, **k): d = {**knobs(R), **k}; json.dump(d, open(R + "/control.tmp", "w"), indent=1); os.replace(R + "/control.tmp", R + "/control.json")
def log(R, n, **r): r = dict(t=time.strftime("%H:%M:%S"), **r); open(f"{R}/{n}", "a").write(json.dumps(r) + "\n"); return r

def jobs(R, job):   # one job from a file, or stay loaded and take jobs as they come ("serve:TAG")
    if not job.startswith("serve:"): yield json.load(open(job)); return
    b = f"{R}/{job[6:]}"; open(b + ".ready", "w").write(str(os.getpid()))
    while True:
        if os.path.exists(b + ".job"):
            j = json.load(open(b + ".job")); os.remove(b + ".job"); yield j; open(b + ".done", "w").write("1")
        else:
            if os.getppid() == 1: return
            time.sleep(.5)

def roll(R, job):   # vLLM; job = {adapter, rows:[{id,question}], n, temperature, max_new, seed, out}
    import torch; from solve import SYSTEM; from vllm import LLM, SamplingParams; from vllm.lora.request import LoRARequest; from transformers import AutoTokenizer
    c = json.load(open(R + "/setup.json")); tok = AutoTokenizer.from_pretrained(c["base"]); im = tok.convert_tokens_to_ids("<|im_end|>"); L = c.get("max_len", 2560); known = {}
    llm = LLM(model=c["base"], dtype=c["dtype"], max_model_len=L, gpu_memory_utilization=.88 if c.get("gpus") == 2 else c["mem"], max_num_seqs=96, generation_config="vllm", enable_prefix_caching=False, seed=0, enable_lora=True, max_lora_rank=32, max_loras=1, enforce_eager=bool(c.get("eager")))
    for j in jobs(R, job):
        P = [tok(tok.apply_chat_template([dict(role="system", content=SYSTEM), dict(role="user", content=r["question"])], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False).input_ids for r in j["rows"]]; assert max(map(len, P)) + j["max_new"] <= L
        ad = os.path.abspath(j["adapter"]); n = known.setdefault(ad, len(known) + 1); t = time.time(); T = j["temperature"]   # a new number for every set of weights, or the engine would keep the old ones
        O = llm.generate([dict(prompt_token_ids=p) for p in P], SamplingParams(n=j["n"], temperature=T, top_p=1.0, max_tokens=j["max_new"], seed=j["seed"], logprobs=0, stop_token_ids=[im]), use_tqdm=False, lora_request=LoRARequest(f"g{n}", n, ad))
        with open(j["out"], "w") as f:
            for r, p, o in zip(j["rows"], P, O):
                for x in o.outputs: f.write(json.dumps(dict(id=r["id"], prompt=p, tokens=list(x.token_ids), logp=[round(d[k].logprob, 5) for k, d in zip(x.token_ids, x.logprobs)], text=x.text.rstrip(), finished=x.finish_reason == "stop")) + "\n")
        n = sum(len(x.token_ids) for o in O for x in o.outputs); print(f"rolled {n} tokens, {n/(time.time()-t):.0f} tok/s", flush=True)

def train(R, job):   # job = {adapter, opt, data:[{prompt,tokens,logp,adv}], out, step}
    import torch, torch.nn.functional as F; from pathlib import Path; from torch.utils.checkpoint import checkpoint; from safetensors.torch import save_file; from train_local import attach, delta, conv
    from transformers import Qwen3_5ForCausalLM; from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
    c = json.load(open(R + "/setup.json")); rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1)); cuda = torch.cuda.is_available(); dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0))) if cuda else torch.device("cpu"); import torch.distributed as dist
    if cuda: torch.cuda.set_device(dev)
    if world > 1: dist.init_process_group("nccl" if cuda else "gloo"); wait = dist.new_group(backend="gloo", timeout=__import__("datetime").timedelta(hours=6))
    def each():   # waits on the CPU, so an idle trainer does not slow the answer engine on the same GPU
        it = jobs(R, job) if rank == 0 else None
        while True:
            x = [next(it, None)] if rank == 0 else [None]
            if world > 1: dist.broadcast_object_list(x, 0, group=wait, device=torch.device("cpu"))
            if x[0] is None: return
            yield x[0]
    fp16 = c["dtype"] == "float16"; scale = [2.0**9 if fp16 else 1.0]
    if not c.get("fast"): qwen.torch_chunk_gated_delta_rule = delta; qwen.causal_conv1d_fn = conv   # "fast": the image has flash-linear-attention
    lm = Qwen3_5ForCausalLM.from_pretrained(c["base"], dtype=torch.float16 if fp16 else torch.bfloat16, attn_implementation="sdpa"); lm.eval().requires_grad_(False); L = len(lm.model.layers); orig, trained = attach(lm, Path(c["init"]), L); lm.to(dev); ps = [getattr(m, n) for m, n in trained.values()]
    for la in lm.model.layers: la.forward = (lambda f: lambda *x, **k: checkpoint(f, *x, use_reentrant=False, **k) if torch.is_grad_enabled() else f(*x, **k))(la.forward)
    def head(h, y):
        z = lm.lm_head(h).float().log_softmax(-1); return z.gather(1, y[:, None])[:, 0], -(z.detach().exp() * z.detach()).sum(-1)
    for j in each():
        k0 = knobs(R); torch.manual_seed(j["step"]); now = __import__("safetensors.torch", fromlist=["x"]).load_file(j["adapter"] + "/adapter_model.safetensors")
        with torch.no_grad(): [getattr(m, n).copy_(now[a]) for a, (m, n) in trained.items()]
        lm.zero_grad(set_to_none=True); S = torch.load(j["opt"], map_location=dev) if j.get("opt") and os.path.exists(j["opt"]) else dict(n=0, m=[torch.zeros_like(p) for p in ps], v=[torch.zeros_like(p) for p in ps])
        scale[0] = S.get("scale", scale[0]); D = J(j["data"]); random.Random(j["step"]).shuffle(D); U = max(1, int(k0["updates"])); parts = [D[i::U] for i in range(U)]; none = dict(full_attention=None, linear_attention=None)
        done = 0
        for u, part in enumerate(parts):
            k = [knobs(R)]
            if world > 1: dist.broadcast_object_list(k, 0)
            k = k[0]
            if k["state"] == "stop": break
            ln = lambda d: len(d["prompt"]) + len(d["tokens"]); part.sort(key=ln); MB, cur = [], []
            for d in part:
                if cur and (len(cur) + 1) * (-(-ln(d) // 128) * 128) > k["mb_tokens"]: MB.append(cur); cur = []
                cur.append(d)
            MB += [cur] if cur else []; st = collections.Counter(); t = time.time(); ndiff = 0.0
            MB.sort(key=lambda B: -len(B) * max(map(ln, B))); cost = [0] * world; mine = []
            for B in MB: q = cost.index(min(cost)); cost[q] += len(B) * max(map(ln, B)); q == rank and mine.append(B)   # each micro-batch to the least loaded GPU
            for B in mine:
                n = -(-max(map(ln, B)) // 128) * 128; ids = torch.zeros(len(B), n, dtype=torch.long); row, col, y, old, adv = [], [], [], [], []
                for i, d in enumerate(B):
                    a, b = len(d["prompt"]), len(d["tokens"]); ids[i, :a+b] = torch.tensor(d["prompt"] + d["tokens"]); row += [i] * b; col += range(a - 1, a + b - 1); y += d["tokens"]; old += d["logp"]; adv += [d["adv"]] * b
                row, col, y, old, adv = (torch.tensor(x, device=dev) for x in (row, col, y, old, adv)); h = lm.model(input_ids=ids.to(dev), attention_mask=none, use_cache=False).last_hidden_state[row, col]
                Z = [checkpoint(head, h[q:q+512], y[q:q+512], use_reentrant=False) for q in range(0, len(y), 512)]; lp = torch.cat([z[0] for z in Z]); ent = torch.cat([z[1] for z in Z]); w = torch.bincount(row, minlength=len(B))[row]
                r = (lp - old).clamp(-10, 10).exp(); lo, hi = 1 - k["clip_low"], 1 + k["clip_high"]; loss = (torch.maximum(-adv * r, -adv * r.clamp(lo, hi)) / w).sum() / len(part) - k["sft"] * (lp * (adv > 0) / w).sum() / len(part); (loss * scale[0]).backward()
                with torch.no_grad(): dl = lp - old; st["loss"] += loss.item(); st["kl"] += ((dl.exp() - 1) - dl).sum().item(); st["clip"] += ((r < lo) | (r > hi)).sum().item(); st["ent"] += ent.sum().item(); st["diff"] += dl.abs().sum().item(); st["n"] += len(y); ndiff = max(ndiff, dl.abs().max().item())
            for p in ps: p.grad = torch.zeros_like(p) if p.grad is None else p.grad.div_(scale[0])
            if world > 1:
                f = torch.cat([p.grad.view(-1) for p in ps]); dist.all_reduce(f); i = 0
                for p in ps: p.grad.copy_(f[i:i+p.numel()].view_as(p)); i += p.numel()
                ks = ("loss", "kl", "clip", "ent", "diff", "n"); z = torch.tensor([float(st[x]) for x in ks], dtype=torch.float64, device=dev); dist.all_reduce(z); st = collections.Counter(dict(zip(ks, z.tolist()))); z = torch.tensor(ndiff, device=dev); dist.all_reduce(z, op=dist.ReduceOp.MAX); ndiff = z.item()
            gn = torch.sqrt(sum(p.grad.square().sum() for p in ps)).item(); r = dict(step=j["step"], update=u, loss=st["loss"], kl=st["kl"]/st["n"], clip_share=st["clip"]/st["n"], entropy=st["ent"]/st["n"], mismatch=st["diff"]/st["n"], mismatch_max=ndiff, grad_norm=gn, lr=k["lr"], sft=k["sft"], tok_s=round(st["n"]/(time.time()-t)), answers=len(part), mem_gb=round(torch.cuda.max_memory_allocated()/2**30, 2) if dev.type == "cuda" else 0)
            bad = not math.isfinite(gn) or not math.isfinite(st["loss"]); r["skipped"] = bad or r["kl"] > k["kl_stop"]; rank == 0 and print(json.dumps(log(R, "updates.jsonl", **r)), flush=True)
            if bad and fp16 and scale[0] > 1: scale[0] /= 4; S["scale"] = scale[0]; lm.zero_grad(set_to_none=True); continue   # overflow in fp16: skip this update, smaller scale
            if bad or r["skipped"]: lm.zero_grad(set_to_none=True); break   # answers no longer match the model: get new ones instead
            S["n"] += 1; q = min(1., k["grad_clip"] / (gn + 1e-6)); done += 1
            with torch.no_grad():
                for p, m, v in zip(ps, S["m"], S["v"]): g = p.grad * q; m.mul_(.9).add_(g, alpha=.1); v.mul_(.999).add_(g.square(), alpha=.001); p.sub_(k["lr"] * (m / (1 - .9**S["n"])) / ((v / (1 - .999**S["n"])).sqrt() + 1e-8))
            lm.zero_grad(set_to_none=True)
        if rank:
            dist.barrier(); cuda and torch.cuda.empty_cache(); continue
        os.makedirs(j["out"], exist_ok=True); s = orig.copy()
        for q_, (m, n) in trained.items(): s[q_] = getattr(m, n).detach().cpu().contiguous(); assert torch.isfinite(s[q_]).all(), q_
        save_file(s, j["out"] + "/adapter_model.safetensors", metadata=dict(format="pt")); shutil.copyfile(j["adapter"] + "/adapter_config.json", j["out"] + "/adapter_config.json"); torch.save(S, R + "/opt.tmp"); os.replace(R + "/opt.tmp", R + "/opt.pt"); print("updates done", done, flush=True)
        if world > 1: dist.barrier()
        cuda and torch.cuda.empty_cache()
    if world > 1: dist.destroy_process_group()

def score(rows, A):   # rows from roll -> right/wrong with the kit's own comparison. Puzzle text is never read, only ids.
    from evaluate import extract_answer, normalize_answer; N = lambda x, r: normalize_answer(x, A[r["id"]][1])
    for r in rows: a = extract_answer(r["text"].rstrip()) if "ANSWER:" in r["text"].upper() else ""; r["answered"] = bool(a); r["ok"] = bool(a) and r["finished"] and N(a, r) == N(A[r["id"]][0], r); r["broken"] = not r["tokens"] or not all(map(math.isfinite, r["logp"]))
    return rows

def loop(R):
    c = json.load(open(R + "/setup.json")); sys.path.insert(0, c.get("kit") or H + "/../../starter_kit/small_brain_big_reasoning_starter_kit"); T = {r["id"]: r for r in J(c["train"]) if len(r["question"]) < 3600}; V = J(c["test"]); A = {i: (r["answer"], r.get("answer_type") or "string") for i, r in T.items()}; AV = {r["id"]: (r["answer"], r.get("answer_type") or "string") for r in V}; os.makedirs(R + "/roll", exist_ok=True)
    os.path.exists(R + "/control.json") or setk(R); S = json.load(open(R + "/state.json")) if os.path.exists(R + "/state.json") else dict(it=0, adapter=c["init"], easy=[], used=[], tests=[], best=None, spent=0.0); t0 = time.time(); save = lambda: json.dump(S, open(R + "/state.json", "w"))
    split = c.get("gpus", 1) == 2; me = os.path.abspath(__file__); live = {}; pend = {}   # two GPUs: engine on 0, trainer on 1, so they can work at the same time
    def stop(tags=None):   # frees the GPUs: the whole process group, or the engine's child would keep the memory
        for x in list(live if tags is None else tags):
            q = live.pop(x, None)
            for s in (signal.SIGTERM, signal.SIGKILL) if q else ():
                try: os.killpg(q.pid, s)
                except ProcessLookupError: pass
                try: q.wait(20)
                except subprocess.TimeoutExpired: pass
        if tags is None or "roll0" in tags: pend.clear()
        time.sleep(3)
    def up(tag, cmd, env={}):
        if tag in live and live[tag].poll() is None: return True
        for x in ("job", "done", "ready"): os.path.exists(f"{R}/{tag}.{x}") and os.remove(f"{R}/{tag}.{x}")
        py = c.get("py_" + cmd, sys.executable); pre = ["-W", "ignore", "-B"]; env = {**env, "CUDA_VISIBLE_DEVICES": dict(roll="0", train="1")[cmd]} if split else env
        live[tag] = subprocess.Popen([py] + pre + [me, cmd, R, "serve:" + tag], stdout=open(f"{R}/{cmd}.log", "a"), stderr=subprocess.STDOUT, env=dict(os.environ, **env), start_new_session=True); t = time.time()
        while not os.path.exists(f"{R}/{tag}.ready"):
            if live[tag].poll() is not None or time.time() - t > 1500: return False
            time.sleep(1)
        return True
    def give(tag, job): json.dump(job, open(f"{R}/{tag}.tmp", "w")); os.path.exists(f"{R}/{tag}.done") and os.remove(f"{R}/{tag}.done"); os.replace(f"{R}/{tag}.tmp", f"{R}/{tag}.job")
    def wait(tags, limit=3600):
        t = time.time()
        while not all(os.path.exists(f"{R}/{x}.done") for x in tags):
            if any(live[x].poll() is not None for x in tags) or time.time() - t > limit: return False
            time.sleep(.5)
        return True
    def phase(cmd, job, name=None):   # engine and trainer stay loaded; only the adapter changes
        t = time.time(); x = cmd + "0"; cmd == "roll" and settle()
        ok = up(x, cmd, dict(PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True") if cmd == "train" else {})
        if ok: give(x, job); ok = wait([x])
        if not ok: stop([x])
        return 0 if ok else 1, time.time() - t
    def settle():   # let answers that are being written ahead finish
        if pend and "ok" not in pend: pend["ok"] = wait(["roll0"]); pend["sec"] = time.time() - pend["t"]
        if pend and not pend["ok"]: stop(["roll0"])
    def draw(it, k):
        rng = random.Random(k["seed"] * 1000 + it); easy = set(S["easy"]); used = set(S["used"]); fresh = [i for i in T if i not in easy and i not in used]
        if len(fresh) < k["puzzles"]: S["used"] = []; fresh = [i for i in T if i not in easy]
        ne = min(len(easy), int(k["puzzles"] * k["easy_share"])); by = collections.defaultdict(list); [by[T[i]["family"]].append(i) for i in rng.sample(fresh, len(fresh))]; fam = list(by); rng.shuffle(fam); pick = rng.sample(sorted(easy), ne)
        while len(pick) < k["puzzles"] and any(by.values()): pick += [by[f].pop() for f in fam if by[f]][:k["puzzles"] - len(pick)]   # spread over types, so no type can take over
        return pick, dict(adapter=S["adapter"], rows=[dict(id=i, question=T[i]["question"]) for i in pick], n=k["samples"], temperature=k["temperature"], max_new=k["max_new"], seed=k["seed"] * 1000 + it, out=f"{R}/roll/it-{it:03d}.jsonl")
    def test(it):
        o = f"{R}/roll/test-{it:03d}.jsonl"; r, dt = phase("roll", dict(adapter=S["adapter"], rows=[dict(id=v["id"], question=v["question"]) for v in V], n=1, temperature=0.0, max_new=1024, seed=0, out=o), "roll")
        if r: log(R, "alarms.jsonl", it=it, alarm="test failed to run"); return
        X = score(J(o), AV); G = collections.defaultdict(list); [G[v["split"]].append(x["ok"]) for v, x in zip(V, X)]; e = dict(it=it, right=sum(x["ok"] for x in X) / len(X), finished=sum(x["answered"] for x in X) / len(X), tokens=sum(len(x["tokens"]) for x in X) / len(X), **{s: sum(g) / len(g) for s, g in G.items()}); log(R, "tests.jsonl", sec=round(dt), **e); S["tests"].append([it, e["right"], S["adapter"]])
        if S["best"] is None or e["right"] >= S["best"][1]: S["best"] = [it, e["right"], S["adapter"]]
        elif e["right"] < S["best"][1] - knobs(R)["test_drop"]:
            log(R, "alarms.jsonl", it=it, alarm=f"test fell {S['best'][1]:.3f} -> {e['right']:.3f}: back to it {S['best'][0]}, lr halved"); S["adapter"] = S["best"][2]; pend.clear(); os.path.exists(R + "/opt.pt") and os.remove(R + "/opt.pt"); setk(R, lr=knobs(R)["lr"] / 2)
        save()
    if not S["tests"]: test(0)
    fails = 0
    while True:
        k = knobs(R)
        if k["rollback"] is not None: settle(); pend.clear(); n = int(k["rollback"]); S["adapter"] = c["init"] if n == 0 else f"{R}/it-{n:03d}"; assert os.path.exists(S["adapter"] + "/adapter_model.safetensors"); os.path.exists(R + "/opt.pt") and os.remove(R + "/opt.pt"); setk(R, rollback=None); log(R, "alarms.jsonl", it=S["it"], alarm=f"manual rollback to {n}"); save()
        if k["state"] == "pause":
            if live: stop()
            time.sleep(5); t0 += 5; continue
        if k["test_now"]: test(S["it"]); setk(R, test_now=0)
        if k["state"] == "stop" or S["spent"] + (time.time() - t0) / 3600 > k["hours"]: break
        it = S["it"] + 1; easy = set(S["easy"]); used = set(S["used"]); settle()
        if pend.get("it") == it and pend.get("ok"): pick, o, r, t_roll, made = pend["pick"], pend["out"], 0, pend["sec"], pend["adapter"]
        else: pick, jb = draw(it, k); o = jb["out"]; made = jb["adapter"]; r, t_roll = phase("roll", jb)
        pend.clear()
        if r:
            fails += 1; log(R, "alarms.jsonl", it=it, alarm=f"answer phase crashed ({r}), nothing trained")
            if fails >= 3: setk(R, state="pause"); log(R, "alarms.jsonl", it=it, alarm="3 crashes: paused"); fails = 0
            continue
        X = score(J(o), A); G = collections.defaultdict(list); [G[x["id"]].append(x) for x in X]; q = {i: sum(x["ok"] for x in g) / len(g) for i, g in G.items()}; broken = sum(x["broken"] for x in X) / len(X)
        m = dict(it=it, made_by=os.path.basename(made), pass_rate=sum(q.values()) / len(q), all_wrong=sum(v == 0 for v in q.values()) / len(q), all_right=sum(v == 1 for v in q.values()) / len(q), finished=sum(x["finished"] for x in X) / len(X), tokens=sum(len(x["tokens"]) for x in X) / len(X), tokens_right=sum(len(x["tokens"]) for x in X if x["ok"]) / max(1, sum(x["ok"] for x in X)), broken=broken, t_roll=round(t_roll))
        S["easy"] = sorted((easy | {i for i, v in q.items() if v == 1}) - {i for i, v in q.items() if v < 1}); S["used"] = sorted(used | set(pick)); D = []
        for i, g in G.items():
            if 0 < q[i] < 1: sd = math.sqrt(q[i] * (1 - q[i])); D += [dict(prompt=x["prompt"], tokens=x["tokens"], logp=x["logp"], adv=(x["ok"] - q[i]) / sd) for x in g]
        if broken > k["broken_max"] or not D: S["it"] = it; save(); log(R, "iters.jsonl", trained=False, **m); log(R, "alarms.jsonl", it=it, alarm=f"broken outputs {broken:.1%} or no mixed groups: not trained"); continue
        if split and k["overlap"] and up("roll0", "roll"): p2, jb = draw(it + 1, k); give("roll0", jb); pend.update(it=it + 1, pick=p2, out=jb["out"], adapter=jb["adapter"], t=time.time())   # next answers while this round trains (weights one round old)
        open(R + "/batch.jsonl", "w").write("".join(json.dumps(d) + "\n" for d in D)); out = f"{R}/it-{it:03d}"; r, t_tr = phase("train", dict(adapter=S["adapter"], opt=R + "/opt.pt", data=R + "/batch.jsonl", out=out, step=it), "train")
        if r or not os.path.exists(out + "/adapter_model.safetensors"):
            fails += 1; log(R, "alarms.jsonl", it=it, alarm=f"training phase crashed ({r}); weights unchanged")
            if fails >= 3: setk(R, state="pause"); log(R, "alarms.jsonl", it=it, alarm="3 crashes: paused"); fails = 0
            S["it"] = it; save(); continue
        fails = 0; S["adapter"] = out; S["it"] = it; S["spent"] += (time.time() - t0) / 3600; t0 = time.time(); log(R, "iters.jsonl", trained=True, used_answers=len(D), t_train=round(t_tr), hours=round(S["spent"], 2), **m); save()
        if it % k["test_every"] == 0: test(it)
    S["spent"] += (time.time() - t0) / 3600; test(S["it"]); save(); stop(); log(R, "alarms.jsonl", it=S["it"], alarm="loop ended")

def show(R):
    f = lambda n: J(f"{R}/{n}") if os.path.exists(f"{R}/{n}") else []; print("TESTS"); [print("  ", {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}) for r in f("tests.jsonl")[-8:]]
    print("  it  pass  all0  all1  done  tok  | grad   kl     clip   entropy mismatch lr"); U = collections.defaultdict(list); [U[r["step"]].append(r) for r in f("updates.jsonl")]
    for r in f("iters.jsonl")[-15:]: u = U.get(r["it"], []); a = lambda k: sum(x[k] for x in u) / max(1, len(u)); print(f"  {r['it']:3d} {r['pass_rate']:.3f} {r['all_wrong']:.3f} {r['all_right']:.3f} {r['finished']:.3f} {r['tokens']:4.0f} | {a('grad_norm'):.3f} {a('kl'):.4f} {a('clip_share'):.4f} {a('entropy'):.3f}   {a('mismatch'):.3f}   {a('lr'):.1e}  {r['t_roll']}s+{r.get('t_train', 0)}s")
    print("ALARMS"); [print("  ", r) for r in f("alarms.jsonl")[-6:]]
if __name__ == "__main__":
    c, R = sys.argv[1:3]
    if c == "set": setk(R, **{k: json.loads(v) if v[:1] in "-0123456789n[tf" else v for k, v in (x.split("=", 1) for x in sys.argv[3:])}); print(open(R + "/control.json").read())
    else: dict(loop=loop, show=show, roll=roll, train=train)[c](*sys.argv[2:])
