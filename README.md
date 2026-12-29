# Team fynmen. Small Brain, Big Reasoning: Qwen3.5-2B with short, explicit reasoning

**Risheendra MN**, team fynmen

A 1.88B-parameter text-only model (Qwen3.5-2B, vision and MTP weights removed) fine-tuned to solve logic and aptitude puzzles in a few short lines, with adaptive voting at inference. No tools, solvers, retrieval or puzzle-dependent code are used at inference: `solve.py` passes the puzzle text to the model and reads back the last `ANSWER:` line.

- **Weights:** https://huggingface.co/risheendra/fynmen-qwen3.5-2b-puzzles (fixed revision: `v1.0, commit c7272ece75c90fb655f06728894ef230b78007ec`) · parameters **1,881,825,088** (tied embeddings counted once) · SHA-256 of `base/model.safetensors`: `5e6885da519d3bf6b6b706b5fb70811f0ff8f831fb24ae7146ee0c3f20ad3cee`
- **Report:** `report/report.pdf` · **Logs of the submitted run:** `logs/stage1_f_joint/` (configuration, seed, loss and learning rate per step, hardware, GPU hours; weights hash in `logs/SHA256SUMS`)

**New here?** `./setup.sh && ./run_demo.sh`, or follow the step-by-step guides in [`docs/WALKTHROUGH.md`](docs/WALKTHROUGH.md). A ready-to-run Kaggle notebook is in `notebook/`.

## Run inference
```
pip install -r requirements.txt
python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/
```
`weights/base/` holds the merged checkpoint. Each puzzle gets 3 samples (the first greedy); only puzzles whose samples disagree get more, up to 5. Every call is limited to 1,024 new tokens. `--time-limit` (95 minutes) stops new sampling rounds in time. On a GPU without bf16 (T4) add `--dtype float16`.

## How the model was made
1. **Data** (`datagen/`, `build_*.py`). Puzzles with solver-verified answers and compact worked solutions:
   - organisers' starter-kit training puzzles; scheduling solutions compressed to lines such as `c7: Kabir = Thu`;
   - our generators: harder versions of the 8 kit families (`gen.py`) and 25 new types (`gen2.py`), each with a program-written trace;
   - puzzles from Reasoning Gym and Udgam solved by the *base model itself*; only solutions whose answer is correct are kept (`self_solve.py`);
   - filtered GSM8K and AQuA-RAT solutions whose final answer matches and whose simple equations are all true (`open_sets.py`).
   `explicit.py` rewrites traces so that no single step hides several operations (letter positions, compass turns, day sums, clock carries) and recomputes the steps it rewrites (8,071 of the 50,000 kit solutions). Steps outside those patterns are not checked. The submitted run used an earlier version of these traces (letter positions and part of the month arithmetic); the evidence-first code traces, weekday numbers and clock carries are only in `data/topup` and `data/targeted`.
2. **Training** (`train.py`): LoRA (r=32) with cross-entropy plus a cosine LLM-JEPA term, on a random half of the steps, that pulls the hidden state after the question towards the hidden state after its own solution. It gave no measurable benefit (see the report). All puzzle types, Kaggle T4 x2, fp16. Two later continuations of this run scored lower and were rejected; their code, data and logs are included as experiments.
3. **Merge** (`merge.py`): text-only base + LoRA -> one plain checkpoint.

## Reproduce the weights
Expected layout: this repo next to `starter_kit/small_brain_big_reasoning_starter_kit/`; a local copy of `Qwen/Qwen3.5-2B` in `$BASE_DIR`. The exact training files are in `data/`, so data generation can be skipped.
```
# Kaggle T4 x2 (or any 2 GPUs with torchrun), about 3.4 hours
torchrun --nproc_per_node 2 train_submitted.py --model $BASE_DIR --train data/stage1/train.jsonl --val data/stage1/val.jsonl --epochs 1 --lr 2e-4 --rank 32 --step-seqs 24 --val-every 250 --save-every 400 --time-limit 7 --jepa 0.5 --out run1
python merge.py --base $BASE_DIR --adapter run1/adapter --out weights/base
```
`train_submitted.py` is the exact trainer of the submitted run (seed 0; torch 2.11, transformers 5.19, peft 0.22, as in its `train_config.json`). `train.py` is the later version with the contrastive JEPA option. `kaggle/push_eval.py` is what we used to start the Kaggle runs as private Kaggle jobs. Data generation from scratch: `make_pool.py`, `self_solve.py`, `open_sets.py`, `build_data.py`, `build_final.py`, `build_topup.py`. The letter-code and calendar generators were improved after the submitted run, so regenerating the data today gives slightly different traces from the included file.

## Datasets and models used
| Source | Licence | Use |
|---|---|---|
| Qwen/Qwen3.5-2B | Apache-2.0 | base model, and author of the self-solved solutions |
| Organisers' starter kit | competition data | training puzzles; dev set for evaluation only |
| Our generators | ours | training and evaluation |
| Reasoning Gym | Apache-2.0 | puzzles and answers |
| Udgam logic puzzles | CC-BY-4.0 | puzzles and answers; its test split for evaluation only |
| GSM8K (train) | MIT | solutions |
| AQuA-RAT (train) | Apache-2.0 | solutions, filtered |

An AI coding assistant (Claude) was used to write code and documentation.

The submitted command scores **0.763** on our 480-puzzle set and **0.789** (0.782 in a second run) on our 1,240-puzzle set. `score.py`, `stats.py` and `votes.py` need the starter kit next to this repo; `solve.py` does not.

## Rejected experiments (kept for the ablations)
| Experiment | Code | Data | Records | Result on our 1,240-puzzle set |
|---|---|---|---|---|
| Submitted model | `train_submitted.py` | `data/stage1` | `logs/stage1_f_joint`, `logs/experiments/f100-eval2.json` | **0.789** |
| Last four layers continued | `train_tpu.py`, `cuda_mixed.sh` | `data/topup` | `logs/experiments/last4layers*` | 0.777 |
| Targeted continuation, all layers | `train_local.py`, `stage2.sh`, `build_targeted.py` | `data/targeted` | `logs/experiments/targeted*` | 0.767 |
| Halfway merge of the two | `last_checks.sh` | | `logs/experiments/midpoint-eval2.json` | 0.772 |

All rows use up to five votes. `EXPERIMENTS.md` is the running log, kept as written.

## Files
`fynmen_demo.mp4` (demo video; source in `video_src/`), `votes.py` (effect of the vote limit), `score.py`, `stats.py` (bootstrap ranges), `probe.py` (shaky tokens and gradient attribution), `data/eval*.jsonl` (our test sets).
