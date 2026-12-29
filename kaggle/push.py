"""push.py NAME DATASET -- <train.py arguments>. Builds a private Kaggle GPU script kernel around train.py and pushes it."""
import json, os, subprocess, sys
USER = os.environ.get("KAGGLE_USERNAME", "YOUR_KAGGLE_USERNAME")
H = os.path.dirname(os.path.abspath(__file__)); name, ds = sys.argv[1:3]; args = sys.argv[sys.argv.index("--") + 1:]
src = open(os.path.join(H, "..", "train.py")).read(); d = os.path.join(H, name); os.makedirs(d, exist_ok=True)
run = f'''import glob, os, subprocess, sys, time
def sh(c): print("$", c, flush=True); return subprocess.run(c, shell=True).returncode
sh("nvidia-smi; python --version; pip list 2>/dev/null | grep -iE '^(torch|triton|transformers|peft) '")
assert sh("pip install -q transformers==5.19.0 peft==0.22.0 flash-linear-attention einops hf_transfer 2>&1 | tail -3") == 0
sh("pip list 2>/dev/null | grep -iE '^(torch|triton|transformers|peft|flash|kernels)'; ls -R /kaggle/input | head -30")
open("train.py", "w").write({src!r})
D = os.path.dirname(sorted(glob.glob("/kaggle/input/**/data_marker.txt", recursive=True))[0])
os.environ.update(TOKENIZERS_PARALLELISM="false", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
args = {args!r}
cmd = ["torchrun", "--nproc_per_node", str(max(1, len([l for l in subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.splitlines() if l]))), "train.py"] + [x.replace("DATA", D) for x in args] + ["--out", "/kaggle/working/run"]
print(cmd, flush=True); r = subprocess.run(cmd).returncode; sh("ls -laR /kaggle/working/run | head -60"); sys.exit(r)
'''
open(os.path.join(d, "run.py"), "w").write(run)
json.dump(dict(id=f"{USER}/{name}", title=name, code_file="run.py", language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
    machine_shape="NvidiaTeslaT4", dataset_sources=[f"{USER}/{ds}"], competition_sources=[], kernel_sources=[], model_sources=[]), open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
sys.exit(subprocess.run(["kaggle", "kernels", "push", "-p", d, "--accelerator", "NvidiaTeslaT4"]).returncode)
