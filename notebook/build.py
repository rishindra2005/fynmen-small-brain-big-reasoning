"""Builds fynmen_walkthrough.ipynb"""
import json
C=[]; md=lambda s:C.append(dict(cell_type="markdown",metadata={},source=s.strip("\n"))); py=lambda s:C.append(dict(cell_type="code",metadata={},source=s.strip("\n"),outputs=[],execution_count=None))
md("""
# Small brain, big reasoning
**Risheendra MN, team fynmen.** A 1.88-billion-parameter model that solves logic and aptitude puzzles by writing short, explicit steps. No calculator, no code, no search: only its own words.

This notebook
1. sets up the model,
2. solves a set of puzzles it was not trained on,
3. shows how it reasons, and how voting settles doubtful answers,
4. shows how it was trained.

**To run it:** GPU **T4 x2**, internet **on**, then *Run All*.
""")
md("## 1. Setup\nvLLM goes into its own environment so that it cannot clash with Kaggle's packages. This takes a couple of minutes.")
py("""
import csv, glob, json, os, subprocess, collections
import pandas as pd, matplotlib.pyplot as plt
from IPython.display import Markdown, display

def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if r.returncode: raise RuntimeError((r.stdout + r.stderr)[-3000:])
    return r.stdout.strip()

print(sh("nvidia-smi -L"))
sh("pip install -q uv && uv venv -q --python 3.13 /tmp/env && uv pip install -q --python /tmp/env/bin/python vllm==0.32.0 transformers==5.19.0 safetensors")
print("environment ready")
""")
py("""
# find the attached datasets, wherever Kaggle mounts them
CODE = os.path.dirname(glob.glob("/kaggle/input/**/solve.py", recursive=True)[0])
WEIGHTS = os.path.dirname(glob.glob("/kaggle/input/**/model.safetensors", recursive=True)[0])
os.makedirs("/tmp/weights", exist_ok=True)
if not os.path.exists("/tmp/weights/base"): os.symlink(WEIGHTS, "/tmp/weights/base")
rows = lambda p: [json.loads(l) for l in open(p)]
print("code:", CODE); print("weights:", WEIGHTS)
""")
md("## 2. Solve some puzzles\n48 puzzles, two from each of 24 types, taken from our own test set. The solver sees only the question. Each puzzle gets three answers; if they disagree, up to five.")
py("""
env = "CUDA_VISIBLE_DEVICES=0 PATH=/tmp/env/bin:$PATH"
sh(f"{env} python {CODE}/solve.py --input {CODE}/examples/puzzles.jsonl --output-dir /kaggle/working/out --weights-dir /tmp/weights --dtype float16 --max-seqs 128")

info = json.load(open("/kaggle/working/out/run_info.json"))
assert info["weight_sha256"]["base/model.safetensors"] == "5e6885da519d3bf6b6b706b5fb70811f0ff8f831fb24ae7146ee0c3f20ad3cee"
print(f"{info['n_params']:,} parameters, weights hash matches")
print(f"{info['n_answered']} of {info['n_puzzles']} answered, {info['mean_generated_tokens']:.0f} tokens per puzzle, {info['wall_seconds']:.0f} s including loading")
""")
md("### How did it do?")
py("""
def norm(x): return "".join(c for c in x.lower() if c.isalnum() or c in ".-/:").rstrip(".")
Q = {r["id"]: r["question"] for r in rows(f"{CODE}/examples/puzzles.jsonl")}
A = {r["id"]: r for r in rows(f"{CODE}/examples/answers.jsonl")}
P = dict(csv.reader(open("/kaggle/working/out/predictions.csv")))
G = collections.defaultdict(list)
for g in rows("/kaggle/working/out/generations.jsonl"): G[g["id"]].append(g)

T = pd.DataFrame([dict(id=i, type=a["family"], split=a["split"], model=P[i], answer=a["answer"], correct=norm(P[i]) == norm(a["answer"]), samples=len(G[i])) for i, a in A.items()])
print(f"{T.correct.sum()} of {len(T)} correct")
T.drop(columns="id")
""")
md("48 puzzles is a demonstration, not a measurement. The measured results are in section 5.")
md("## 3. Read its reasoning\nThe model compresses what repeats the puzzle and spells out what it computes.")
py("""
def show(i, k=0):
    display(Markdown(f"**Puzzle ({A[i]['family']})**\\n\\n{Q[i]}"))
    print(G[i][k]["text"]); print(f"\\ncorrect answer: {A[i]['answer']}\\n" + "-" * 80)

seen = set()
for r in T[T.correct].itertuples():
    if r.type in ("coding", "h_direction", "blood", "u_ages") and r.type not in seen: seen.add(r.type); show(r.id)
""")
md("### When it is unsure, it votes\nIf the first three answers disagree, more are written and the majority wins. Below: puzzles where the samples disagreed, right or wrong.")
py("""
def answer(t): return t.rsplit("ANSWER:", 1)[-1].strip() if "ANSWER:" in t else "(none)"
V = pd.DataFrame([dict(type=r.type, samples=" | ".join(answer(g["text"]) for g in G[r.id]), final=r.model, answer=r.answer, correct=r.correct) for r in T.itertuples() if r.samples > 3])
pd.set_option("display.max_colwidth", 120); V
""")
md("### A mistake, in full\nMost wrong solutions break at one step and then follow it faithfully.")
py("""
wrong = T[~T.correct]
show(wrong.iloc[0].id) if len(wrong) else print("no mistakes this time")
""")
md("""
## 4. How it was trained
* **Base:** Qwen3.5-2B (Apache-2.0), text part only.
* **Data:** 26,921 worked solutions: competition puzzles, our own generators, open datasets, and puzzles the base model solved correctly by itself.
* **Method:** LoRA (rank 32), one pass, 3.4 hours on Kaggle's two free T4 GPUs.
""")
py("""
steps = pd.DataFrame(rows(f"{CODE}/logs/stage1_f_joint/steps.jsonl"))
col = "ce" if "ce" in steps else "loss"
fig, ax = plt.subplots(figsize=(8, 3.6), facecolor="white")
ax.plot(steps["step"], steps[col].rolling(20, min_periods=1).mean(), color="#257de0", lw=2)
ax.set_title("Training loss (mean of 20 steps)", loc="left", color="#191919"); ax.set_xlabel("training step", color="#666666"); ax.set_ylim(0)
ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e6e6e6", lw=.8); ax.tick_params(colors="#666666"); plt.show()
""")
md("One row of the training data:")
py("""
with open(f"{CODE}/data/stage1/train.jsonl") as f: ex = next(r for r in map(json.loads, f) if r["family"] == "h_coding")
display(Markdown(ex["question"])); print(ex["solution"])
""")
md("## 5. Measured results\nScore on our own 1,240 puzzles, with the competition's formula (seen^0.3 x harder^0.3 x unseen^0.4), up to five votes unless marked.")
py("""
R = [("Submitted model", "f100-eval2"), ("Nine votes instead of five", "f100-most9-eval2"), ("Last four layers trained further", "last4layers-eval2"),
     ("Half of the targeted update", "midpoint-eval2"), ("Trained further on weak types", "targeted-eval2")]
S = pd.DataFrame([(n, json.load(open(f"{CODE}/logs/experiments/{f}.json"))["vote"]["objective"]) for n, f in R] + [("Original Qwen, one answer", json.load(open(f"{CODE}/logs/experiments/b-base-eval2.json"))["greedy"]["objective"])], columns=["model", "score"])[::-1]
fig, ax = plt.subplots(figsize=(8, 3.4), facecolor="white")
b = ax.barh(S.model, S.score, height=.55, color=["#257de0" if m == "Submitted model" else "#b9c0c9" for m in S.model])
ax.bar_label(b, fmt="%.3f", padding=5, color="#191919"); ax.set_xlim(0, 1); ax.set_xticks([]); ax.spines[["top", "right", "bottom"]].set_visible(False); ax.tick_params(left=False, colors="#191919"); plt.show()
""")
md("""
**What we learned**
* **Short is not enough.** When one written step hides three operations, a small model guesses. Compress what repeats the puzzle; spell out what computes.
* **Lower loss is not better reasoning.** Two of the rejected models had lower validation loss than the one we submitted.
* **New puzzle types are still hard.** An earlier version, tested on types it had never trained on, only matched the original model when each gave one answer (0.595 against 0.591).

These are our own test sets, and the submitted model was trained on all of their puzzle types (not on these puzzles). On a second set of 480 puzzles it scored 0.763. Differences of a few hundredths are within noise.

**More:** the attached code dataset has the full report (`report/report.pdf`), step-by-step guides (`docs/WALKTHROUGH.md`), all training data and the logs.
""")
json.dump(dict(cells=[dict(c,id=f"c{i}") for i,c in enumerate(C)],metadata=dict(kernelspec=dict(name="python3",display_name="Python 3",language="python"),language_info=dict(name="python")),nbformat=4,nbformat_minor=5),open("fynmen_walkthrough.ipynb","w"),indent=1)
