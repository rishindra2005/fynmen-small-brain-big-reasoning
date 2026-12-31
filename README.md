# Team fynmen. Small Brain, Big Reasoning: Qwen3.5-2B with short, explicit reasoning

**Risheendra MN**, team fynmen

Qwen3.5-2B (text part only) plus a small LoRA adapter trained to solve logic and aptitude puzzles in a few short lines. The adapter answers three times. If its answers agree, they stand. If not, the puzzle is probably unfamiliar: the original model answers too, compares the different answers, and all answers vote. 1.92B parameters in total. No tools, solvers, retrieval or puzzle-dependent code are used at inference: `solve.py` passes the puzzle text to the model and reads back the last `ANSWER:` line.

- **Weights:** https://huggingface.co/risheendra/fynmen-qwen3.5-2b-puzzles (fixed revision `v3.0`) · **1,915,463,488** parameters: 1,881,825,088 original (tied embeddings counted once) + 33,638,400 adapter · SHA-256 of `base/model.safetensors`: `c1a5c3ae408fb25123e3ed98a2da14922600009b392a63a9e83457d9c0971521`, of `adapter/adapter_model.safetensors`: `8b375de1f287b7a2d42961cca291afa3c932b3419583af1fa8b787197da94b95`
- **Report:** `report/report.pdf` · **Logs of the submitted weights:** `logs/stage1_f_joint/` (first round) and `logs/breadth_b/` (second round): configuration, seed, loss and learning rate per step, hardware, GPU hours. All weight hashes: `logs/SHA256SUMS`

**New here?** `./setup.sh && ./run_demo.sh`, or follow the step-by-step guides in [`docs/WALKTHROUGH.md`](docs/WALKTHROUGH.md). A ready-to-run Kaggle notebook is in `notebook/`.

## Run inference
```
pip install -r requirements.txt
python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/
```
`weights/base/` is the original text model and `weights/adapter/` our LoRA, kept separate so that vLLM can switch it on and off. Every puzzle gets 3 answers with the adapter on (the first greedy). If they disagree:

1. the original model (adapter off) gives 3 answers;
2. it then sees the puzzle again with the list of different answers, works it out and picks one, twice. These two votes count double;
3. if no answer holds 60% of the votes, 6 more answers from the original model and 3 more with the adapter are added. The most votes win.

The program never looks inside the puzzle text; it only compares the models' own answers. Every call is limited to 1,024 new tokens. About 3,600 tokens per puzzle; 1,797 puzzles took 75 minutes on an 8 GB RTX 4070 Laptop GPU, so 2,000 would take about 83. `--time-limit` (108 minutes) skips a sampling round that would not finish in time. On a GPU without bf16 (T4) add `--dtype float16`.

## How the model was made
1. **Data** (`datagen/`, `build_*.py`). Puzzles with solver-verified answers and compact worked solutions:
   - organisers' starter-kit training puzzles; scheduling solutions compressed to lines such as `c7: Kabir = Thu`;
   - our generators: harder versions of the 8 kit families (`gen.py`) and 25 new types (`gen2.py`), each with a program-written trace;
   - puzzles from Reasoning Gym and Udgam solved by the *base model itself*; only solutions whose answer is correct are kept (`self_solve.py`);
   - filtered GSM8K and AQuA-RAT solutions whose final answer matches and whose simple equations are all true (`open_sets.py`).
   `explicit.py` rewrites traces so that no single step hides several operations (letter positions, compass turns, day sums, clock carries) and recomputes the steps it rewrites (8,071 of the 50,000 kit solutions). Steps outside those patterns are not checked. The first round used an earlier version of these traces (letter positions and part of the month arithmetic); the evidence-first code traces, weekday numbers and clock carries are in `data/topup`, `data/targeted` and, as a part of it, `data/breadth`.
2. **First round** (`train_submitted.py`): LoRA (r=32) with cross-entropy plus a cosine LLM-JEPA term, on a random half of the steps, that pulls the hidden state after the question towards the hidden state after its own solution. It gave no measurable benefit (see the report). All puzzle types, Kaggle T4 x2, fp16. Three continuations of this run were rejected; their code, data and logs are included as experiments.
3. **Second round, for breadth** (`breadth/`, `train.py`): the same adapter, trained further on 17,885 solutions over 127 puzzle types (`data/breadth`):
   - 9,028 written by the *original* model itself on Reasoning Gym, Udgam, GLM-5.2-Logic-Puzzles and SynLogic puzzles, kept only when the answer is right;
   - 3,027 right answers of the first-round model on new puzzles of its weakest types;
   - 5,830 explicit traces from before, so that it does not forget.
4. **Assemble** (`merge.py`): text-only original model next to the LoRA adapter, not merged.

## Reproduce the weights
Expected layout: this repo next to `starter_kit/small_brain_big_reasoning_starter_kit/`; a local copy of `Qwen/Qwen3.5-2B` in `$BASE_DIR`. The exact training files are in `data/`, so data generation can be skipped.
```
# Kaggle T4 x2 (or any 2 GPUs with torchrun), about 3.4 hours
torchrun --nproc_per_node 2 train_submitted.py --model $BASE_DIR --train data/stage1/train.jsonl --val data/stage1/val.jsonl --epochs 1 --lr 2e-4 --rank 32 --step-seqs 24 --val-every 250 --save-every 400 --time-limit 7 --jepa 0.5 --out run1
python merge.py --base $BASE_DIR --out weights/base        # text part of the original model, unchanged
# second round, about 2.4 hours
torchrun --nproc_per_node 2 train.py --model $BASE_DIR --train data/breadth/train.jsonl --val data/breadth/val.jsonl --init-adapter run1/adapter --epochs 1 --lr 1e-4 --rank 32 --step-seqs 24 --val-every 250 --save-every 300 --time-limit 3.8 --jepa 0.1 --jepa-p 0.25 --jepa-mode nce --out run2
cp -r run2/adapter weights/adapter
```
Seed 0 in both rounds. `train_submitted.py` is the exact trainer of the first round, `train.py` of the second ( torch 2.11, transformers 5.19, peft 0.22, as in its `train_config.json`). `kaggle/push_eval.py` is what we used to start the Kaggle runs as private Kaggle jobs. The second round's data: `breadth/breadth.py`, `breadth/build_open2.py` + `breadth/selfsolve_open.py`, `breadth/build_rft_q.py` + `breadth/rft.py`, then `breadth/build_b.py`; these scripts are kept as they ran and expect our working folders, so use the included files. First-round data from scratch: `make_pool.py`, `self_solve.py`, `open_sets.py`, `build_data.py`, `build_final.py`, `build_topup.py`. The letter-code and calendar generators were improved after the first round, so regenerating the data today gives slightly different traces from the included file.

## Datasets and models used
| Source | Licence | Use |
|---|---|---|
| Qwen/Qwen3.5-2B | Apache-2.0 | base model, and author of the self-solved solutions (the first-round model wrote the rejection-sampled ones) |
| Organisers' starter kit | competition data | training puzzles; dev set for evaluation only |
| Our generators | ours | training and evaluation |
| Reasoning Gym | Apache-2.0 | puzzles, answers and answer checkers |
| [ianncity/GLM-5.2-Logic-Puzzles](https://huggingface.co/datasets/ianncity/GLM-5.2-Logic-Puzzles) | Apache-2.0 | questions and final answers only; solutions are our model's own |
| MiniMaxAI/SynLogic (easy) | MIT | questions and answers |
| Udgam logic puzzles | CC-BY-4.0 | puzzles and answers; its test split for evaluation only |
| GSM8K (train) | MIT | solutions |
| AQuA-RAT (train) | Apache-2.0 | solutions, filtered |

An AI coding assistant (Claude) was used to write code and documentation.

## Results
Our own test sets, official formula. *Set 1*: 880 puzzles, 400 of them from 10 types that appear in no training file. *Set 2*: 837 new puzzles of the same kinds.

| | Known | Harder | Never trained on | Combined, set 1 | Combined, set 2 |
|---|---|---|---|---|---|
| First-round adapter only, up to 5 votes (set 1) | 0.787 | 0.721 | 0.463 | 0.620 | |
| Version 2.0: original model decides if unsure (set 1) | 0.783 | 0.692 | 0.657 | 0.704 | 0.696 |
| New voting, first-round adapter (set 1) | 0.804 | 0.733 | 0.700 | 0.740 | 0.742 |
| **Submitted: new voting, second-round adapter** (set 1) | 0.800 | 0.796 | 0.708 | **0.760** | **0.765** |

The voting rule was chosen on these two sets, so its gain is somewhat optimistic. Row 3 used more votes per puzzle than row 4 (5,645 against 3,577 tokens).

**Held-out check.** 360 puzzles of 12 further types, written before the last experiments and used once, at the end: version 2.0 64.4%, new voting 69.7% with the first-round adapter and 69.4% with the second (250 right against 251). We had planned to change the adapter only if it was not lower here. We took one puzzle (26 only one solves, 27 only the other) as a tie. Details: `logs/final_solver_v3/comparison.txt`. `solve_v2.py` is the earlier solver. `score.py` and `stats.py` need the starter kit next to this repo; `solve.py` does not.

**After version 3.0: DPO and GRPO (`reinforcement/`).** We trained a second adapter to replace the original model in the vote. It gives better single answers, but not a better solver: on 300 further puzzles of 12 new types, written after all training, it solves 68.7% against 70.0% for the submitted solver. The submitted model is unchanged since version 3.0.

## Earlier and rejected experiments (kept for the ablations)
| Experiment | Code | Data | Records | Result on our 1,240-puzzle set |
|---|---|---|---|---|
| First-round adapter, always on | `train_submitted.py` | `data/stage1` | `logs/stage1_f_joint`, `logs/experiments/f100-eval2.json` | **0.789** |
| Second round of training (G) | `train.py` | `data/topup` | `logs/experiments/stage2_g`, `logs/experiments/g100-eval2.json` | 0.811 |
| Last four layers continued | `train_tpu.py`, `cuda_mixed.sh` | `data/topup` | `logs/experiments/last4layers*` | 0.777 |
| Targeted continuation, all layers | `train_local.py`, `stage2.sh`, `build_targeted.py` | `data/targeted` | `logs/experiments/targeted*` | 0.767 |
| Halfway merge of the two | `last_checks.sh` | | `logs/experiments/midpoint-eval2.json` | 0.772 |

G is the best model here but the worst on types it never saw (0.333 against 0.412 with three votes). Inside the version 2.0 solver the two tie (0.709 against 0.704, range -0.018 to +0.027), with G lower on new types (0.608 against 0.657), so G was not used: `g_report.py`, `logs/final_solver/f_vs_g.txt`.

This table is older: its 1,240-puzzle set contains only types the adapter was trained on, and all rows are single models with up to five votes (`solve_single.py`). `EXPERIMENTS.md` is the running log, kept as written.

## Files
`fynmen_demo.mp4` (demo video; source in `video_src/`), `votes.py` (effect of the vote limit), `score.py`, `stats.py` (bootstrap ranges), `probe.py` (shaky tokens and gradient attribution), `data/eval*.jsonl` (our test sets).
