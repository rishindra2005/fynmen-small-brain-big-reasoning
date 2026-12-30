"""Builds fynmen_walkthrough.ipynb"""
import json
C=[]; md=lambda s:C.append(dict(cell_type="markdown",metadata={},source=s.strip("\n"))); py=lambda s:C.append(dict(cell_type="code",metadata={},source=s.strip("\n"),outputs=[],execution_count=None))
md("""
# Small brain, big reasoning
**Risheendra MN, team fynmen.** Qwen3.5-2B with a small add-on (1.92 billion parameters in total) that solves logic and aptitude puzzles by writing short, explicit steps. No calculator, no code, no search: only its own words.

This notebook
1. sets up the model,
2. solves a set of puzzles it was not trained on,
3. shows how it reasons, and what it does when it is unsure,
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
WEIGHTS = os.path.dirname(glob.glob("/kaggle/input/**/adapter_model.safetensors", recursive=True)[0])
# the solver expects weights/base (original model) and weights/adapter (our training)
for f in os.listdir(WEIGHTS):
    d = "/tmp/weights/" + ("adapter" if f.startswith("adapter") else "base"); os.makedirs(d, exist_ok=True)
    if not os.path.exists(f"{d}/{f}"): os.symlink(f"{WEIGHTS}/{f}", f"{d}/{f}")
rows = lambda p: [json.loads(l) for l in open(p)]
print("code:", CODE); print("weights:", WEIGHTS)
""")
md("## 2. Solve some puzzles\n48 puzzles, two from each of 24 types, taken from our own test set. The solver sees only the question. Our add-on answers each puzzle three times. If the answers disagree, it is switched off, the original model answers too and compares the candidates, and all answers vote.")
py("""
env = "CUDA_VISIBLE_DEVICES=0 PATH=/tmp/env/bin:$PATH"
sh(f"{env} python {CODE}/solve.py --input {CODE}/examples/puzzles.jsonl --output-dir /kaggle/working/out --weights-dir /tmp/weights --dtype float16")

info = json.load(open("/kaggle/working/out/run_info.json"))
assert info["weight_sha256"]["base/model.safetensors"] == "c1a5c3ae408fb25123e3ed98a2da14922600009b392a63a9e83457d9c0971521"
assert info["weight_sha256"]["adapter/adapter_model.safetensors"] == "8b375de1f287b7a2d42961cca291afa3c932b3419583af1fa8b787197da94b95"
print(f"{info['n_params']:,} parameters, weights hashes match")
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

T = pd.DataFrame([dict(id=i, type=a["family"], split=a["split"], model=P[i], answer=a["answer"], correct=norm(P[i]) == norm(a["answer"]), answered_by="original" if any(g["model"] == "original" for g in G[i]) else "tuned") for i, a in A.items()])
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
    if r.answered_by == "tuned" and r.type in ("coding", "h_direction", "blood", "u_ages") and r.type not in seen: seen.add(r.type); show(r.id)
""")
md("### When it is unsure, it asks the original model\nAnswers that disagree are the sign of an unfamiliar puzzle. Then the original model answers, looks at all the different answers and picks one (`compares`, counted double). If it is still close, both answer some more. The most votes win.")
py("""
def answer(t): return t.rsplit("ANSWER:", 1)[-1].strip() if "ANSWER:" in t else "(none)"
V = pd.DataFrame([dict(type=r.type, tuned=" | ".join(answer(g["text"]) for g in G[r.id] if g["model"] == "tuned"), original=" | ".join(answer(g["text"]) for g in G[r.id] if g["model"] == "original"), compares=" | ".join(answer(g["text"]) for g in G[r.id] if g["model"] == "compare"), final=r.model, answer=r.answer, correct=r.correct) for r in T.itertuples() if r.answered_by == "original"], columns=["type", "tuned", "original", "compares", "final", "answer", "correct"])
pd.set_option("display.max_colwidth", 120); V
""")
md("### A mistake, in full\nMost wrong solutions break at one step and then follow it faithfully.")
py("""
wrong = T[~T.correct]
show(wrong.iloc[0].id, k=len(G[wrong.iloc[0].id]) - 3) if len(wrong) else print("no mistakes this time")
""")
md("""
## 4. How it was trained
* **Base:** Qwen3.5-2B (Apache-2.0), text part only.
* **Round 1:** 26,921 worked solutions: competition puzzles, our own generators, open datasets, and puzzles the base model solved correctly by itself. 3.4 hours on Kaggle's two free T4 GPUs.
* **Round 2, for breadth:** 17,885 solutions over 127 puzzle types, half of them in the original model's own words. 2.4 hours.
* **Method:** LoRA (rank 32), one pass each. The plot shows round 1.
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
md("## 5. Measured results\n880 puzzles: 240 known, 240 harder, and 400 of 10 types that appear in no training file.")
py("""
S = pd.DataFrame(dict(split=["Known types", "Harder", "Never trained on"], tuned=[0.787, 0.721, 0.463], both=[0.800, 0.796, 0.708]))
fig, ax = plt.subplots(figsize=(8, 3.6), facecolor="white"); w = .36
for k, (c, col, lab) in enumerate((("tuned", "#257de0", "first round of training only"), ("both", "#f47230", "submitted: second round + voting with the original"))):
    b = ax.bar([i + (k - .5) * (w + .02) for i in range(3)], S[c], w, color=col, label=lab); ax.bar_label(b, fmt="%.2f", padding=3, color="#191919")
ax.set_xticks(range(3), S.split); ax.set_ylim(0, 1.05); ax.set_yticks([]); ax.spines[["top", "right", "left"]].set_visible(False); ax.tick_params(bottom=False, colors="#191919")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.1), ncol=2); plt.show()
""")
md("Combined with the competition's formula: **0.620** for the first round alone, **0.760** for the submitted version. On the never-trained types, the original model alone scores 0.700.")
md("""
**What we learned**
* **Short is not enough.** When one written step hides three operations, a small model guesses. Compress what repeats the puzzle; spell out what computes.
* **Lower loss is not better reasoning.** Two of the rejected models had lower validation loss than the one they started from.
* **Training can teach recognition instead of reasoning.** On types it had never seen, our first trained model scored 0.46 and the original 0.70. So the original model gets a say whenever ours disagrees with itself, and the second round trained on many more kinds of puzzle.

These are our own test sets. The voting rule was chosen on the same puzzles, so the true gain may be smaller; on 360 held-out puzzles it was 69% against 64% for our previous version. Differences of a few hundredths are within noise.

**More:** the attached code dataset has the full report (`report/report.pdf`), step-by-step guides (`docs/WALKTHROUGH.md`), all training data and the logs.
""")
json.dump(dict(cells=[dict(c,id=f"c{i}") for i,c in enumerate(C)],metadata=dict(kernelspec=dict(name="python3",display_name="Python 3",language="python"),language_info=dict(name="python")),nbformat=4,nbformat_minor=5),open("fynmen_walkthrough.ipynb","w"),indent=1)
