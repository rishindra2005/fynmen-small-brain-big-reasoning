# Experiment log (proxy set: 480 puzzles, 160 seen / 160 harder / 160 unseen types; objective uses the official formula)
| run | greedy obj | seen | harder | unseen | vote obj | mean tokens (greedy) | notes |
|---|---|---|---|---|---|---|---|
| base Qwen3.5-2B | 0.365 | .275 | .219 | .662 | - | 694 | 179/295 wrong answers hit the cap |
| smoke, 36 steps, kit only | 0.350 | .312 | .219 | .544 | 0.420 (up to 9 votes) | 262 | unseen falls when training on kit data alone |

- 06:56 IST: innov-a-sft and innov-a-jepa started (18,980 rows, 1 epoch, 8 generator types + public equivalents held out).
- Bug fixed: merged folder loaded a different tokenizer class (1 of 12,002 texts split differently).
- Bug fixed: 8 min kernel compile was counted as training speed when fitting the schedule to the time limit.
| innov-a-sft x1.00 (T4, up to 5 votes) | 0.628 | .750 | .700 | .506 | 0.659 | 150 | 18,980 rows; 8 generator types held out |
| innov-a-sft x0.85 | 0.650 | .719 | .694 | .575 | **0.684** | 146 | blending towards base recovers unseen types |
| innov-a-sft x0.70 | 0.605 | .613 | .631 | .581 | 0.641 | 153 | |

- 160 puzzles per split, so gaps of a few points between scales are within noise.
- 09:47 IST: innov-f-joint started (26,921 rows, SFT + JEPA, all types, trains then scores itself). innov-a2-joint (same recipe, 8 types held out) follows when a GPU slot frees.
| innov-a-jepa x1.00 (cosine JEPA, T4, up to 5 votes) | 0.640 | .725 | .738 | .525 | 0.631 | 149 | not distinguishable from plain SFT (vote diff -0.027, 95% range -0.070..+0.016) |
| 50/50 weight average of SFT and JEPA | 0.632 | .706 | .725 | .525 | 0.634 | 143 | no gain |
| innov-a-jepa x0.70 | 0.577 | .556 | .600 | .575 | 0.642 | 149 | |

- Cosine JEPA partly collapsed: other-puzzle similarity 0.954 (plain SFT 0.159), loss 0.002-0.009 after step 100. Replaced by an in-batch contrastive version (`--jepa-mode nce`, weight 0.1).
- `harder` uses the same generators as training, so it is optimistic; `unseen` in eval.jsonl is 8 self-written types. eval2.jsonl (1,240 puzzles) has 19 unseen types, 11 third-party.
- 10:09 IST innov-f-joint resubmitted (first copy deleted by mistake): data F 26,921 rows, cosine JEPA 0.5, scored on eval.jsonl (nothing is unseen for it).
- 10:16 IST innov-a2-joint: data A4 30,680 rows (incl. GSM8K MIT, AQuA-RAT Apache-2.0), nce JEPA, scored on eval2.jsonl with the base model alongside.
- Ready but not launched: kaggle/innov-f2-joint (data F2, 35,436 rows, all types, nce JEPA).
| innov-f-joint x1.00 (T4, up to 5) | 0.763 | .700 | .700 | .869* | 0.767 | 141 | *trained on these types; data F |
| innov-f-joint x1.00 (organisers' stack, bf16, up to 9) | 0.773 | .694 | .731 | .875* | 0.789 | 140 | 372 s for 480 puzzles on an RTX 4070 Laptop |
| innov-a2-joint x0.85, eval2 (1,240 puzzles, 19 unseen types) | 0.652 | .696 | .692 | .595 | 0.709 | 210 | base on the same set: 0.385 greedy, unseen .591 |
| innov-a2-joint x1.00, eval2 | 0.659 | .717 | .700 | .592 | 0.699 | 197 | |
- 18:25 IST: innov-g-topup (from innov-f-joint, 19,420 rows, explicit dates and codes) and innov-eval-b1 (f-joint and f+a2 average on eval2) submitted.
- 20:38 IST: targeted stage 2 (runs/t2, 350 steps, all 24 layers, lr 1e-4, 4,380 rows from build_targeted.py) scored on eval2, up to 5 votes: 0.767 vs F100 0.789 (diff -0.022 [-0.047, +0.003]). h_coding 10->23/30, but seating 24->18, series 25->20, u_height_order 40->33. Rejected; F100 stays.
- Kaggle innov-eval-b1: F100 0.787 (T4, fp16), F + A2 average 0.737.
- 20:40 IST: last checks, no training: midpoint of F and t2 (up to 5 votes), F100 with up to 9 votes.
- 20:52 IST: midpoint of F and t2: 0.772 (diff to F100 -0.016 [-0.037, +0.004]). Rejected.
- 21:07 IST: F100 with up to 9 votes: 0.781 (1,180 tokens/puzzle) vs 0.789 with up to 5 (827). Replay within that run: 5 votes 0.782, 7 votes 0.787. No gain beyond 5, so the default is 5. FINAL: F100, first 3, most 5.
- 21:27 IST: wrote 10 puzzle types that are in no training file (build_novel.py). Up to 5 votes: original model 0.700, F100 0.463, F at 0.85 0.460, F at 0.70 0.478. Training made the model worse on unfamiliar types.
- 21:40 IST: found and fixed a crash in solve.py when the model ends with an empty ANSWER line.
- 21:56 IST: other prompts on F100, one answer each, new types: current 0.388, careful 0.463, appended 0.393, plain 0.430, no system prompt 0.528 (known types slightly lower). Not used; superseded by the next step.
- 22:16 IST: replay: if F's first three answers agree keep them, else use the original model. Built as solve.py with the adapter unmerged in vLLM (solve_duo.py).
- 22:44 IST: FINAL. Adapter on, original model when its three answers disagree, 960 puzzles: known 0.783, harder 0.692, never trained on 0.657, combined 0.704 vs 0.620 for F100 with up to 5 votes (+0.084 [+0.058, +0.111]). 1,652 tokens per puzzle, 1,423 s on an RTX 4070 Laptop.
- 23:05 IST: G (second Kaggle round) checked. Eval2, up to 5 votes: 0.811 vs 0.789 for F100. In the final solver (replay with the original model's saved answers, 35 of 880 missing): known 0.808, harder 0.762, never trained on 0.608, combined 0.709 vs 0.704, change +0.005 [-0.018, +0.027]. Rule set beforehand: switch only if new types do not get worse. They did, so F stays.
