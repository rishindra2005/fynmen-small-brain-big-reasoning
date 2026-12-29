"""push_eval.py NAME SPEC [SPEC ...] [-- solve.py args]   scores merged models on Kaggle T4x2, one job per GPU at a time.
SPEC: label=base  or  label=KERNEL:scale[+KERNEL:scale...]   (KERNEL = finished training kernel whose run/adapter is used)"""
import json, os, re, subprocess, sys
USER = os.environ.get("KAGGLE_USERNAME", "YOUR_KAGGLE_USERNAME")
H = os.path.dirname(os.path.abspath(__file__)); E = os.path.dirname(H); K = E + "/../starter_kit/small_brain_big_reasoning_starter_kit/"
av = sys.argv[1:]; extra = av[av.index("--")+1:] if "--" in av else ["--first", "3", "--most", "5"]; av = av[:av.index("--")] if "--" in av else av
ev = "data/eval.jsonl"
if "--eval" in av: i = av.index("--eval"); ev = av[i+1]; del av[i:i+2]
push = "--no-push" not in av; av = [x for x in av if x != "--no-push"]
train = None   # --train DATASET "train.py args": train first in the same kernel, then score; use KERNEL name "self" in the specs
if "--train" in av: i = av.index("--train"); train = (av[i+1], av[i+2].split()); del av[i:i+3]
name, specs = av[0], av[1:]
F = {f"entry/{f}": open(f"{E}/{f}").read() for f in ("solve.py", "merge.py", "score.py")}; F["entry/data/eval.jsonl"] = open(f"{E}/{ev}").read()
if train: F["entry/train.py"] = open(f"{E}/train.py").read()
F.update({f"starter_kit/small_brain_big_reasoning_starter_kit/{f}": open(K + f).read() for f in ("evaluate.py", "validate.py")})
kern = sorted({p.split(":")[0] for s in specs for p in s.split("=")[1].split("+")} - {"base", "self"} | {x[7:] for x in (train[1] if train else []) if x.startswith("KERNEL:")})
run = f'''import glob, json, os, subprocess, sys, threading, queue, time
F = json.loads({json.dumps(json.dumps(F))}); specs = {specs!r}; extra = {extra!r}
def sh(c, **k): print("$", c[:300], flush=True); return subprocess.run(c, shell=True, **k).returncode
sh("nvidia-smi -L; find /kaggle/input -name 'adapter_model.safetensors'")
os.makedirs("/tmp/w", exist_ok=True); os.chdir("/tmp/w")
for p, t in F.items(): os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "w").write(t)
train = {train!r}
if train:
    assert sh("pip install -q transformers==5.19.0 peft==0.22.0 flash-linear-attention einops hf_transfer 2>&1 | tail -3") == 0
    D = os.path.dirname(sorted(glob.glob("/kaggle/input/**/data_marker.txt", recursive=True))[0])
    r = subprocess.run(["torchrun", "--nproc_per_node", "2", "entry/train.py"] + [os.path.dirname([p for p in glob.glob("/kaggle/input/**/run/adapter/adapter_model.safetensors", recursive=True) if x[7:] in p.split("/")][0]) if x.startswith("KERNEL:") else x.replace("DATA", D) for x in train[1]] + ["--out", "/kaggle/working/run"], env=dict(os.environ, TOKENIZERS_PARALLELISM="false", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")).returncode
    print("train exit", r, flush=True)
    if r: sys.exit(r)
sh("pip install -q uv 2>&1 | tail -1"); assert sh("uv venv -q --python 3.13 /tmp/v && uv pip install -q --python /tmp/v/bin/python vllm==0.32.0 transformers==5.19.0 safetensors 2>&1 | tail -5") == 0
PY = "/tmp/v/bin/python"; sh(PY + " -c \\"import torch,vllm,transformers;print(torch.__version__,vllm.__version__,transformers.__version__,torch.cuda.device_count())\\"")
assert sh(PY + " -c \\"from huggingface_hub import snapshot_download as d; d('Qwen/Qwen3.5-2B', local_dir='/tmp/w_hf')\\"") == 0
os.chdir("entry"); O = "/kaggle/working/runs"
with open("inputs.jsonl", "w") as f: [f.write(json.dumps(dict(id=r["id"], question=r["question"]), ensure_ascii=False) + "\\n") for r in map(json.loads, open("data/eval.jsonl"))]
def adapter(k):
    if k.startswith("self"): return "/kaggle/working/run/" + ("adapter" if k == "self" else k[5:])   # self or self/ckpt-N
    c = [p for p in glob.glob("/kaggle/input/**/run/adapter/adapter_model.safetensors", recursive=True) if k in p.split("/")]; assert len(c) == 1, (k, c); return os.path.dirname(c[0])
q = queue.Queue(); [q.put(s) for s in specs]; bad = []
def work(g):
    while True:
        try: s = q.get_nowait()
        except queue.Empty: return
        lab, rec = s.split("="); o = f"{{O}}/{{lab}}"; os.makedirs(o, exist_ok=True); t = time.time(); log = open(o + "/log.txt", "w")
        try:
            ad = [] if rec == "base" else ["--adapter"] + [adapter(p.split(":")[0]) + ":" + p.split(":")[1] for p in rec.split("+")]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), VLLM_USE_FLASHINFER_SAMPLER="0"); R = lambda c: subprocess.run(c, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
            r = [R([PY, "merge.py", "--base", "/tmp/w_hf", "--out", f"/tmp/w/{{lab}}/base"] + ad)]
            e2 = dict(env, HF_HUB_OFFLINE="1"); r += [subprocess.run([PY, "solve.py", "--input", "inputs.jsonl", "--output-dir", o, "--weights-dir", f"/tmp/w/{{lab}}", "--dtype", "float16", "--max-seqs", "128"] + (["--first", "1", "--most", "1"] if rec == "base" else extra), stdout=log, stderr=subprocess.STDOUT, env=e2).returncode]
            p = subprocess.run([PY, "score.py", o], capture_output=True, text=True); print(f"===== {{lab}} ({{rec}}) exit {{r}} {{time.time()-t:.0f}}s\\n" + p.stdout + p.stderr[-800:], flush=True)
            if any(r) or p.returncode: bad.append(lab); print(open(o + "/log.txt").read()[-5000:], flush=True)
        except Exception as x: bad.append(lab); print("=====", lab, "FAILED", repr(x), flush=True)
        subprocess.run(["rm", "-rf", f"/tmp/w/{{lab}}"])
T = [threading.Thread(target=work, args=(g,)) for g in range(2)]; [t.start() for t in T]; [t.join() for t in T]; print("failed:", bad); sys.exit(bool(bad))
'''
d = os.path.join(H, name); os.makedirs(d, exist_ok=True); open(d + "/run.py", "w").write(run); compile(run, "run.py", "exec")
json.dump(dict(id=f"{USER}/{name}", title=name, code_file="run.py", language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True, machine_shape="NvidiaTeslaT4",
    dataset_sources=[f"{USER}/{train[0]}"] if train else [], competition_sources=[], kernel_sources=[f"{USER}/{k}" for k in kern], model_sources=[]), open(d + "/kernel-metadata.json", "w"), indent=1)
if not push: sys.exit(0)
sys.exit(subprocess.run(["kaggle", "kernels", "push", "-p", d, "--accelerator", "NvidiaTeslaT4"]).returncode)
