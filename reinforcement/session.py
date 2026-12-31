"""One training session on two T4s: optional DPO, then GRPO, each stage starting from the last one's weights. Private."""
import glob, json, os, shutil, subprocess, sys, time
t0 = time.time(); F = json.loads(@@FILES@@); C = json.loads(@@CONF@@); K = "/kaggle/working"
def sh(c): print("$", c[:300], flush=True); return subprocess.run(c, shell=True).returncode
os.makedirs("/tmp/w/kit", exist_ok=True); os.chdir("/tmp/w"); [open(p, "w").write(t) for p, t in F.items()]; sh("nvidia-smi -L; free -g | sed -n 2p; df -h /tmp | tail -1")
E = dict(os.environ, TOKENIZERS_PARALLELISM="false", VLLM_USE_FLASHINFER_SAMPLER="0", VLLM_NO_USAGE_STATS="1"); L = lambda n: open(f"{K}/{n}", "a"); hours = lambda: (time.time() - t0) / 3600
B = subprocess.Popen([sys.executable, "-u", "bridge.py", C["gist"], C["name"], C["out"]], stdout=L("bridge.log"), stderr=subprocess.STDOUT)
D = os.path.dirname(glob.glob("/kaggle/input/**/line_marker.txt", recursive=True)[0])
assert sh("pip install -q transformers==5.19.0 peft==0.22.0 flash-linear-attention einops hf_transfer 2>&1 | tail -3") == 0
assert sh("pip install -q uv 2>&1 | tail -1; uv venv -q --python 3.13 /tmp/v && uv pip install -q --python /tmp/v/bin/python vllm==0.32.0 transformers==5.19.0 safetensors 2>&1 | tail -5") == 0
assert sh("""python -c "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen3.5-2B', local_dir='/tmp/hf')" && python merge.py --base /tmp/hf --out /tmp/w/base && rm -rf /tmp/hf""") == 0
assert "c1a5c3ae408fb25123e3ed98a2da14922600009b392a63a9e83457d9c0971521" in subprocess.run("sha256sum base/model.safetensors", shell=True, capture_output=True, text=True).stdout, "base model differs"
init = "/tmp/w/start"
if C["start"] == "zero":   # an adapter that changes nothing
    import torch; from safetensors.torch import save_file; os.makedirs(init); torch.manual_seed(0); s = {}
    for k, shape in json.load(open(D + "/shapes.json")).items(): s[k] = torch.zeros(shape) if "lora_B" in k else torch.nn.init.kaiming_uniform_(torch.empty(shape), a=5 ** .5)
    save_file(s, init + "/adapter_model.safetensors", metadata=dict(format="pt")); shutil.copy(D + "/adapter_config.json", init)
else: A = [p for p in glob.glob("/kaggle/input/**/adapter_model.safetensors", recursive=True)]; assert len(A) == 1, A; shutil.copytree(os.path.dirname(A[0]), init)
sh(f"sha256sum {init}/adapter_model.safetensors"); bad = []
def head(src, dst, n): open(dst, "w").writelines(open(src).readlines()[:n] if n else open(src))
if C["dpo_hours"]:
    head(D + "/pairs.jsonl", "/tmp/w/pairs.jsonl", C.get("dpo_n")); head(D + "/val_pairs.jsonl", "/tmp/w/val_pairs.jsonl", C.get("val_n"))
    r = subprocess.run(["torchrun", "--nproc_per_node", "2", "dpo.py", "--model", "/tmp/w/base", "--pairs", "/tmp/w/pairs.jsonl", "--val", "/tmp/w/val_pairs.jsonl", "--init-adapter", init, "--control", "/tmp/dpo_ctl.json", "--time-limit", str(C["dpo_hours"]), "--save-every", str(C.get("dpo_save", 25)), "--out", K + "/dpo"], env=dict(E, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"), stdout=L("dpo.log"), stderr=subprocess.STDOUT).returncode
    print("dpo exit", r, f"{hours():.2f} h", flush=True); bad += ["dpo"] if r else []
    if os.path.exists(K + "/dpo/adapter/adapter_model.safetensors"): init = K + "/dpo/adapter"
Q = K + "/grpo"; os.makedirs(Q); json.dump({**C["grpo"], "hours": round(C["hours"] - hours() - .15, 2)}, open(Q + "/control.json", "w")); head(D + "/test.jsonl", "/tmp/w/test.jsonl", C.get("test_n"))
json.dump(dict(base="/tmp/w/base", init=init, train=D + "/train.jsonl", test="/tmp/w/test.jsonl", dtype="float16", mem=.42, max_seqs=64, fast=1, gpus=2, kit="/tmp/w/kit", py_roll="/tmp/v/bin/python", py_train=sys.executable), open(Q + "/setup.json", "w"))
start = lambda: subprocess.Popen([sys.executable, "-u", "grpo.py", "loop", Q], env=E, stdout=L("grpo.log"), stderr=subprocess.STDOUT); P = start(); again = 0
while True:
    time.sleep(20)
    if P.poll() is not None:   # after a crash go on from the last saved round, with clean GPUs
        sh("for p in $(pgrep -f '[s]erve:(roll|train)0'); do kill -9 -$p; done"); time.sleep(5)
        if P.returncode == 0 or again >= 8 or hours() > C["hours"] - .3: break
        again += 1; open(Q + "/alarms.jsonl", "a").write(json.dumps(dict(alarm=f"loop crashed, exit {P.returncode}; restart {again}")) + "\n"); P = start(); continue
    if hours() > C["hours"] + .3: print("session limit", flush=True); P.terminate(); time.sleep(15); P.kill(); P.wait(); break
bad += ["grpo"] if P.returncode else []; print("grpo exit", P.returncode, f"{hours():.2f} h", flush=True); sh(f"touch {K}/finished.log; tail -n 30 {K}/grpo.log {K}/bridge.log; tail -n 8 {Q}/roll.log {Q}/train.log; python grpo.py show {Q}")
for x in sorted(glob.glob(Q + "/it-*"))[:-1]:   # keep every fifth and the best, to stay small
    b = json.load(open(Q + "/state.json"))["best"]; keep = int(x[-3:]) % 5 == 0 or (b and b[2] == x); keep or shutil.rmtree(x)
time.sleep(1); B.kill(); print("failed stages:", bad); sys.exit(bool(bad))
