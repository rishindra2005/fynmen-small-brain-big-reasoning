# SFT, DPO and GRPO for a better second opinion (not part of the submitted model)
A second adapter, trained from the original model, was meant to take over the original model's part in the vote. It gives better single answers, but the full solver did not get better, so version 3.0's model stays. Section 2 of the report has the numbers, `../EXPERIMENTS.md` the running log.

| Step | Files |
|---|---|
| SFT on the model's own short correct solutions | `build_c.py`, trained with `../train.py` |
| DPO on its own right and wrong answers | `build_dpo.py`, `dpo.py` |
| GRPO, two T4s: one writes answers, one trains | `choose_puzzles.py`, `grpo.py`, `session.py` (template of the Kaggle job; a script fills in the files and settings) |
| Monitoring | `guard.py` (halves the learning rate when answers narrow), `variety.py`, `weights_look.py`, `weights_plot.py` |
| Solver with two adapters | `solve_v4.py` |
| Comparison with version 3.0 | `score_v4.py`, `mix.py`, `build_novel3.py` + `novel3.jsonl` (300 new puzzles), `score_z.py` |

`logs/a` = SFT + DPO + GRPO, `logs/b` = SFT + GRPO (second start, from round 6 of a first run that crashed). `logs/SESSIONS.md` lists every setting changed during the runs and why. The scripts are kept as they ran; their paths point to our working folder. These runs used the free Kaggle quota of a teammate's account.
