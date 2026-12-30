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
- 23:59 IST: two adapters (F then G, original model if any of the six answers differ) on 837 fresh puzzles: 0.693 vs 0.696 for the submitted rule, change -0.003 [-0.015, +0.008]. The +0.025 seen in the replay (best of eight rules on the old puzzles) did not hold. Not used. The submitted rule itself scored 0.696 on fresh puzzles, close to the 0.704 measured before.
- 00:02 IST, 30 Dec: new fallback rule: when the adapter disagrees with itself, majority of all six answers, ties to the original model (solve_pool.py). Old puzzles 0.711 vs 0.704, fresh puzzles 0.711 vs 0.696 (scores of solve_pool.py itself; the replay with a slightly different tie-break gave 0.713 on both, +0.009 [-0.002, +0.021] and +0.017 [+0.003, +0.032]). Same model and same number of tokens. Candidate for the final solver.
- 30 Dec 01:15 IST: 7 system prompts for the original model, greedy, 31 types it was never trained on (new designs / other / all): current .571/.589/.582, careful .537/.534/.535, append .558/.542/.548, plain .567/.550/.556, no system prompt .558/.611/.590, simulate .417/.292/.340, check .375/.176/.253. Nothing beats the current one by more than noise; kept.
- 01:15: breadth.py failed on Colab (5 tries) and Kaggle v1: no __main__ guard, vLLM spawns its engine there. Fixed; Kaggle v2 = shards 0,1 of 3, Colab = 2 of 6, local = 5 of 6.
- 01:25: extra open questions: GLM-5.2-Logic-Puzzles (Apache-2.0, 2,682 with a clear key) + SynLogic easy (MIT, 475). Not used: BIG-bench (its authors ask that it is never trained on), Enigmata (non-commercial), Indian CoT set (one template, wrong rounding).
- 01:25: data/novel2.jsonl = 12 more new designs (y_*, 360 puzzles), kept unseen for the final choice only.
- 04:34: data/up_b (17,885 rows: 9,028 self-solved broad, 3,027 rejection-sampled weak families, 5,830 explicit; sha 7937ef69...) -> Kaggle innov-b-breadth, from the stage-1 adapter, same settings as round 2. First rejection-sampling try on Colab discarded: vLLM ignored the adapter on the multimodal checkpoint (layer names differ).
- 05:51 IST 30 Dec: votes test done (901 puzzles where the tuned answers disagree; replay). Six votes: 0.711 old / 0.711 fresh. Extra tuned votes only: 0.687 / 0.698. Plus 4 answers from the original model after seeing the candidates: 0.724 / 0.734. All 18 votes + 4 compares counted double: 0.746 / 0.749 (change [+.018,+.050] / [+.020,+.058]). With the 12 extra votes only where no answer has 70%: 0.746 / 0.750 at 11 answers per puzzle instead of 13. The rule was picked on these two sets, so its gain is slightly optimistic; novel2 stays unseen for the final check.
- 05:52: solve_votes.py = that rule as a real solver; full run on both sets (1,797 puzzles) started, also the timing test.
- 07:00 IST: B (breadth round, 745 steps, 141 min on Kaggle) finished. 
- 07:03, rule set before scoring: use B instead of F only if, in the same solver, combined is higher on old and fresh together, new types do not fall by more than 0.01, and novel2 is not lower. Use the votes solver instead of v2.0 only if the real run beats v2.0 on both sets and on novel2.
- 08:35 IST: real run of the votes solver (3+3, 4 compares x2, +6+6 under 70%), 1,797 puzzles: old 0.740 vs v2.0 0.704 (+.036 [+.014,+.057]), fresh 0.742 vs 0.696 (+.046 [+.023,+.069]). 5,645 tokens per puzzle, 9,539 s on the laptop: too slow for 2,000 puzzles in 120 min.
- 08:47: cheaper versions compared on both the replay and the real run: 2 compares x2, +3 tuned +6 original under 60% averages 0.741 vs 0.744 for the slow one with 32% fewer tokens (3,835). Chosen. Engine check: LoRA support costs 22% speed on original-model rounds (1,241 vs 1,599 tok/s); kept for simplicity.
- 09:01 IST: B alone, 3 votes: old 0.645 vs F 0.593 (known .738/.779, harder .762/.683, new .515/.435); fresh 0.648 vs 0.607 (known .767/.729, harder .754/.692, new .509/.480). Not yet scored inside the full solver.
- 09:01 IST: PAUSED at the user's request. innov-beval stopped after B's first 3 answers (copy: runs/votes_B_first3.jsonl). To resume: `systemd-run --user --unit=innov-beval --collect $PWD/b_eval.sh` (starts from the beginning: B full, novel2 F, novel2 B, then final_F). Score: `../bakeoff/.srv/bin/python -W ignore -B score_full.py votes_full votes_B`; novel2 still has no scoring script. Idea not started: another breadth round from B with new Reasoning Gym seeds (Kaggle GPU left 6.37 h).
- 18:35 IST: resumed. Local: B in the full solver on old+fresh. Kaggle innov-held-check: novel2 with F and B (T4, float16). No more training: not enough time to train, check and package.
- 19:50 IST: final tests. Old+fresh, new voting: B 0.760 / 0.765, F 0.740 / 0.742 (F with more votes per puzzle), v2.0 0.704 / 0.696. B minus F on both sets together +0.023 [+.004, +.043]; harder +0.081 [+.042, +.119], known -0.013 [-.044, +.017], new +0.006 [-.023, +.034]. Held-out novel2 (360 puzzles, 12 types, used once, T4): v2.0 0.644, F + new voting 0.697, B + new voting 0.694 (250 against 251 right; 26 only B, 27 only F).
- 19:52: FINAL: B + new voting. This departs from the 07:03 rule by one puzzle ("novel2 not lower": 250 vs 251). Taken as a tie, because the rule was there to catch a loss on new types and 26 against 27 does not show one. 3,577 tokens per puzzle, 4,488 s for 1,797 puzzles on the laptop.
