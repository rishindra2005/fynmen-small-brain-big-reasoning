# Walkthrough

Six short guides. Do 1 to try the model; the others explain how it was made.

## 1. Run the model on your own GPU
Linux, an NVIDIA GPU with 8 GB or more, about 15 GB of free disk.
```
git clone https://github.com/rishindra2005/fynmen-small-brain-big-reasoning && cd fynmen-small-brain-big-reasoning
./setup.sh        # environment + weights, checks the SHA-256
./run_demo.sh     # solves the puzzles in examples/ and compares the answers
```
Your own puzzles: one JSON object per line, `{"id": "p1", "question": "..."}`, then
```
export PATH="$PWD/.venv/bin:$PATH"
python solve.py --input my_puzzles.jsonl --output-dir out/ --weights-dir weights/
```
| Output file | Contents |
|---|---|
| `out/predictions.csv` | `id,answer` |
| `out/generations.jsonl` | every sample the model wrote, so you can read its reasoning |
| `out/run_info.json` | settings, weights hash, tokens, time |

## 2. Run it on Kaggle, without a GPU of your own
Open the notebook `notebook/fynmen_walkthrough.ipynb` (also on Kaggle as *fynmen-small-brain-big-reasoning*), choose **GPU T4 x2**, internet **on**, and press **Run All**. The weights, code and data come from the attached Kaggle datasets. A T4 has no bf16, so the notebook passes `--dtype float16`.

## 3. How one answer is made
1. `solve.py` puts the puzzle in a fixed prompt. The text is never parsed.
2. With our adapter **on**, the model writes three solutions: one greedy, two sampled at temperature 0.6.
3. If all three agree, that is the answer. On familiar puzzles, unanimous answers were right more than nine times in ten.
4. If they disagree, the adapter is switched **off** and the original model writes three solutions. Then it gets the puzzle together with the different answers and decides which one is right, twice; these count double. If no answer has 60% of the votes, nine more solutions are added (six original, three with the adapter). The most votes win.
5. An answer is whatever follows the last `ANSWER:` the model wrote.

Why: our training made the model much better on familiar puzzle types and worse on types it had never seen. Disagreement is the sign that a puzzle is unfamiliar.

## 4. The training data
`data/stage1/train.jsonl` has the exact 26,921 rows of the first training round, `data/breadth/train.jsonl` the 17,885 rows of the second. To rebuild the first round's data from scratch, put the organisers' starter kit in `../starter_kit/small_brain_big_reasoning_starter_kit/` and run:

| Step | Script | Makes |
|---|---|---|
| 1 | `datagen/make_pool.py` | puzzles from Reasoning Gym and Udgam |
| 2 | `datagen/self_solve.py` | the base model's own solutions, kept only when correct (needs a GPU) |
| 3 | `datagen/open_sets.py` | filtered GSM8K and AQuA-RAT solutions |
| 4 | `build_data.py`, `build_final.py` | the mixed training file |
| 5 | `build_topup.py`, `build_targeted.py` | the data of the rejected continuations |

`datagen/gen.py` and `gen2.py` are our puzzle generators; `python datagen/check.py gen 200 -q` tests them. They were improved after the first round, so a rebuild differs slightly from the included file. Use the included file to reproduce the weights.

## 5. Train and assemble
On Kaggle T4 x2, about 3.4 hours for the first round and 2.4 for the second. Download `Qwen/Qwen3.5-2B` to `$BASE_DIR` first.
```
pip install -r requirements-train.txt
torchrun --nproc_per_node 2 train_submitted.py --model $BASE_DIR --train data/stage1/train.jsonl --val data/stage1/val.jsonl --epochs 1 --lr 2e-4 --rank 32 --step-seqs 24 --val-every 250 --save-every 400 --time-limit 7 --jepa 0.5 --out run1
python merge.py --base $BASE_DIR --out weights/base     # original model, text part
torchrun --nproc_per_node 2 train.py --model $BASE_DIR --train data/breadth/train.jsonl --val data/breadth/val.jsonl --init-adapter run1/adapter --epochs 1 --lr 1e-4 --rank 32 --step-seqs 24 --val-every 250 --save-every 300 --time-limit 3.8 --jepa 0.1 --jepa-p 0.25 --jepa-mode nce --out run2
cp -r run2/adapter weights/adapter
```
Loss, learning rate and hardware are written to `run1/logs/` and `run2/logs/`; ours are in `logs/stage1_f_joint/` and `logs/breadth_b/`. A rerun on other hardware gives similar, not bit-identical, weights.

## 6. Measure it
These need the starter kit next to the repo, because they use the organisers' scoring code.
```
python score.py out/ --data data/eval/eval.jsonl                 # score per split and puzzle type
python stats.py out_a/ out_b/ --data data/eval/eval.jsonl        # is the difference real?
python probe.py MERGED_MODEL out/failures.jsonl probe_out        # where in a wrong solution the model was unsure (after score.py)
```
`out/` must come from solving that same evaluation file.

## If something goes wrong
| Problem | Fix |
|---|---|
| `CUDA out of memory` | close other GPU programs, or add `--max-seqs 48` |
| T4 or another GPU without bf16 | add `--dtype float16` |
| `Permission denied: 'nvcc'` | `PATH` contains a folder you cannot read; put your CUDA `bin` folder first in `PATH` |
| `ninja` not found | `export PATH="$PWD/.venv/bin:$PATH"` |
| `No module named 'evaluate'` | the starter kit is not next to the repo (needed for guide 6 only) |
