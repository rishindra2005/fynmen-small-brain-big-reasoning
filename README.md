# Team fynmen. Small Brain, Big Reasoning: Qwen3.5-2B with short, explicit reasoning

**Risheendra MN**, team fynmen

Qwen3.5-2B (text part only) plus a small LoRA adapter trained to solve logic and aptitude puzzles in a few short lines. The adapter answers three times. If its answers agree, they stand; if not, the puzzle is probably unfamiliar, and the original model decides. 1.92B parameters in total. No tools, solvers, retrieval or puzzle-dependent code are used at inference: `solve.py` passes the puzzle text to the model and reads back the last `ANSWER:` line.

- **Weights:** https://huggingface.co/risheendra/fynmen-qwen3.5-2b-puzzles (fixed revision `v2.0`) · **1,915,463,488** parameters: 1,881,825,088 original (tied embeddings counted once) + 33,638,400 adapter · SHA-256 of `base/model.safetensors`: `c1a5c3ae408fb25123e3ed98a2da14922600009b392a63a9e83457d9c0971521`, of `adapter/adapter_model.safetensors`: `30d513c39ab885bdeb48fddda565b16fc4793c58cb595a7b77e3b0f64a5d3a50`
- **Report:** `report/report.pdf` · **Logs of the submitted run:** `logs/stage1_f_joint/` (configuration, seed, loss and learning rate per step, hardware, GPU hours; weights hash in `logs/SHA256SUMS`)

**New here?** `./setup.sh && ./run_demo.sh`, or follow the step-by-step guides in [`docs/WALKTHROUGH.md`](docs/WALKTHROUGH.md). A ready-to-run Kaggle notebook is in `notebook/`.

## Run inference
```
pip install -r requirements.txt
python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/
```
`weights/base/` is the original text model and `weights/adapter/` our LoRA, kept separate so that vLLM can switch it on and off. Every puzzle gets 3 answers with the adapter on (the first greedy). Only if they disagree, 3 answers with the adapter off, whose majority wins. The puzzle text plays no part in that decision. Every call is limited to 1,024 new tokens. `--time-limit` (95 minutes) stops new sampling rounds in time. On a GPU without bf16 (T4) add `--dtype float16`.

## How the model was made
1. **Data** (`datagen/`, `build_*.py`). Puzzles with solver-verified answers and compact worked solutions:
   - organisers' starter-kit training puzzles; scheduling solutions compressed to lines such as `c7: Kabir = Thu`;
   - our generators: harder versions of the 8 kit families (`gen.py`) and 25 new types (`gen2.py`), each with a program-written trace;
   - puzzles from Reasoning Gym and Udgam solved by the *base model itself*; only solutions whose answer is correct are kept (`self_solve.py`);
   - filtered GSM8K and AQuA-RAT solutions whose final answer matches and whose simple equations are all true (`open_sets.py`).
   `explicit.py` rewrites traces so that no single step hides several operations (letter positions, compass turns, day sums, clock carries) and recomputes the steps it rewrites (8,071 of the 50,000 kit solutions). Steps outside those patterns are not checked. The submitted run used an earlier version of these traces (letter positions and part of the month arithmetic); the evidence-first code traces, weekday numbers and clock carries are only in `data/topup` and `data/targeted`.
2. **Training** (`train.py`): LoRA (r=32) with cross-entropy plus a cosine LLM-JEPA term, on a random half of the steps, that pulls the hidden state after the question towards the hidden state after its own solution. It gave no measurable benefit (see the report). All puzzle types, Kaggle T4 x2, fp16. Three later continuations of this run were rejected; their code, data and logs are included as experiments.
3. **Assemble** (`merge.py`): text-only original model next to the LoRA adapter, not merged.

## Reproduce the weights
Expected layout: this repo next to `starter_kit/small_brain_big_reasoning_starter_kit/`; a local copy of `Qwen/Qwen3.5-2B` in `$BASE_DIR`. The exact training files are in `data/`, so data generation can be skipped.
```
# Kaggle T4 x2 (or any 2 GPUs with torchrun), about 3.4 hours
torchrun --nproc_per_node 2 train_submitted.py --model $BASE_DIR --train data/stage1/train.jsonl --val data/stage1/val.jsonl --epochs 1 --lr 2e-4 --rank 32 --step-seqs 24 --val-every 250 --save-every 400 --time-limit 7 --jepa 0.5 --out run1
python merge.py --base $BASE_DIR --out weights/base        # text part of the original model, unchanged
cp -r run1/adapter weights/adapter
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

## Results
480 known and harder puzzles plus 400 from 10 types that appear in no training file (`build_novel.py`), official formula:

| | Known | Harder | Never trained on | Combined |
|---|---|---|---|---|
| Adapter only, up to 5 votes | 0.787 | 0.721 | 0.463 | 0.620 |
| **Submitted: adapter, original model if unsure** | 0.783 | 0.692 | 0.657 | **0.704** |

The rule was chosen after seeing answers to these puzzles, so treat the size of the gain as optimistic. `score.py` and `stats.py` need the starter kit next to this repo; `solve.py` does not.

## Earlier and rejected experiments (kept for the ablations)
| Experiment | Code | Data | Records | Result on our 1,240-puzzle set |
|---|---|---|---|---|
| Submitted adapter, always on | `train_submitted.py` | `data/stage1` | `logs/stage1_f_joint`, `logs/experiments/f100-eval2.json` | **0.789** |
| Second round of training (G) | `train.py` | `data/topup` | `logs/experiments/stage2_g`, `logs/experiments/g100-eval2.json` | 0.811 |
| Last four layers continued | `train_tpu.py`, `cuda_mixed.sh` | `data/topup` | `logs/experiments/last4layers*` | 0.777 |
| Targeted continuation, all layers | `train_local.py`, `stage2.sh`, `build_targeted.py` | `data/targeted` | `logs/experiments/targeted*` | 0.767 |
| Halfway merge of the two | `last_checks.sh` | | `logs/experiments/midpoint-eval2.json` | 0.772 |

G is the best model here but the worst on types it never saw (0.333 against 0.412 with three votes). Inside the submitted solver the two tie (0.709 against 0.704, range -0.018 to +0.027), with G lower on new types (0.608 against 0.657), so we kept the first run: `g_report.py`, `logs/final_solver/f_vs_g.txt`.

This table is older: its 1,240-puzzle set contains only types the adapter was trained on, and all rows are single models with up to five votes (`solve_single.py`). `EXPERIMENTS.md` is the running log, kept as written.

## Files
`fynmen_demo.mp4` (demo video; source in `video_src/`), `votes.py` (effect of the vote limit), `score.py`, `stats.py` (bootstrap ranges), `probe.py` (shaky tokens and gradient attribution), `data/eval*.jsonl` (our test sets).
