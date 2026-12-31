# Log (times in IST)

## 31 Dec, about 07:00 - first check from the cloud session
Data uploaded about 06:50. Both sessions RUNNING. No knobs changed.
- a: round 3 done. pass 0.627, 0.627, 0.660; entropy 0.101, 0.103, 0.109; kl 0.0005, 0.0002, 0.0001; clip under 0.003; no alarms. Only the start test so far (right 0.551, new 0.565, known 0.500).
- b (second run): start test only: right 0.500, new 0.542, known 0.354. First run's start was 0.509 / 0.560 / 0.333, so within chance. No training round uploaded yet.
- Datasets live-a, live-b, both notebooks and this repository are private (checked).
- Limits of the cloud session: reading works; `ctl.sh set`, `run` and `probe` do not, because the GitHub proxy refuses the settings gist (403). `ctl.sh status` fails in the Kaggle CLI's token check; status is read by a direct API call instead.

## 31 Dec, about 07:05 - round 4 of a, speed check
Data uploaded about 06:57. No knobs changed: nothing meets a rule for a change, and the settings gist is still refused.
- a round 4: pass 0.725, all0+all1 0.531 (limit 0.6), entropy 0.105, kl 0.0003, no alarms. b: no round uploaded yet.
- Speed: answer writing (GPU 0, about 480 tok/s, 455-534 s a round) is the slow part; training on GPU 1 takes 234-291 s, peak 5.8 GB by torch.

## 31 Dec, about 07:15 - first test of a, first round of b
Merged main (knobs route, guard, probe). No knobs changed: no rule calls for it. No alarms, both RUNNING.
- The Action "knobs" failed: secret GIST_TOKEN is not set. Read-only until the owner adds it.
- a test after round 5: right 0.597 (start 0.551), new 0.649 (0.565), known 0.417 (0.500; only 48 puzzles, noise). Round 5: pass 0.584, all0+all1 0.406, entropy 0.098, kl 0.0005.
- a variety, rounds 1-6: different_answers 2.41, 2.55, 2.27, 2.11, 2.45, 2.31; top_opening 0.057, loops 0.
- b round 1: pass 0.518, entropy 0.179, kl 0.0006, mismatch 0.006 (update 0: 0.0008). Variety 2.56, 2.30. Training took 953 s because the first update was slow (54 tok/s); since then 430-458 tok/s.
- 07:15, correction: GIST_TOKEN was set between the two Action runs, but GitHub answers 401 Unauthorized, so the token itself is not accepted. Still read-only.

## 31 Dec, about 07:20 - settings route works
- Token replaced. Re-ran the Action on the owner's commit 38d60a1: "sent: ['b.json']". This sent b test_drop 0.08 -> 0.081 (the owner's relay test, no real effect). No other knob changed.

## 31 Dec, about 07:30 - owner asked for active tuning; a lr 2e-5 -> 3e-5
The owner lifted the rule "change only when a rule calls for it". Privacy rules stay.
- **a: lr 2e-5 -> 3e-5.** Why: kl 0.0002-0.0005 and clip about 0.002 over 6 rounds, entropy steady (0.10), test rising. b runs 4e-5 at kl 0.0015 without trouble. Go back to 2e-5 if entropy < 0.06, variety < 1.8 for two rounds, or the test falls more than 0.04 over two tests.
- b: unchanged until its first test after round 5.
- Test answers cut at 1024 tokens: a 26 of 216 (start and round 5), b 42 of 216 (start). None loop; they are long step-by-step lists (bulbs, coins, painted, scheduling, seating).
- Weights of a against the DPO adapter: change 0.082, 0.093, 0.103, 0.111 after rounds 3-6, about the square root of the round, so mostly noise. Averaging the last checkpoints is worth a test after the sessions end.
- New: analyze.py (weights, cut answers), watch.py (wakes on tests, alarms, stops, stale uploads).
- **a: sft 0.1 -> 0.05** (about 07:28). Why: in round 7 (unfinished) entropy is 0.089 and variety 2.05, both a little lower. sft pulls towards its own right answers and so narrows it; less of it balances the higher lr.
- Other knobs, looked at and left: temperature (trainer and engine must use the same), max_new (the test also stops at 1024), clip, kl_stop, grad_clip (far from their limits), overlap (already on), mb_tokens (training is not the slow part). Next to try, one at a time: easy_share, test_every, updates, puzzles.
- charts/training.png, charts/weights.png come from plot.py. Weight change is spread evenly over the layers (0.10-0.13), a little more in the first ones.

## 31 Dec, about 07:43 - 30-minute checks, watcher fixed
- Checks now at :18 and :48 UTC (07:48, 08:18, ... IST), besides the watcher. The watcher was blind from 07:26 to 07:42 (wrong folder); fixed, it now remembers what it reported and says so when it cannot read.
- Arrived: a lr 3e-5 and sft 0.05 (from round 8-9), b test_drop 0.081.
- a rounds 7-9: pass 0.686, 0.631, 0.670; done 0.930, 0.904, 0.873 (falling, answers longer: 427 -> 520 tokens); kl 0.0002; entropy 0.087, 0.103, 0.095; variety 2.05, 2.05, 2.00. No alarms. Test after round 10 is next.
- b round 4: pass 0.617, done 0.842, kl 0.0007, entropy 0.164, variety 2.16. No alarms.

## 31 Dec, about 07:49 - check, no changes
Both RUNNING, no alarms, watcher running. Latest uploads about 07:41: a finished round 9, b was in round 5. The tests of a (round 10) and b (round 5) are due next, so no knob is touched before them.
- Weights of a: change 0.137 after round 9 (0.111 after round 6), still about the square root of the round.

## 31 Dec, about 07:58 - new tests; b sft 0.1 -> 0.3
| Test | right | new | known | cut at 1024 |
|---|---|---|---|---|
| a start / round 5 / round 10 | 0.551 / 0.597 / 0.616 | 0.565 / 0.649 / 0.667 | 0.500 / 0.417 / 0.438 | 26 / 26 / 26 |
| b start / round 5 | 0.500 / 0.500 | 0.542 / 0.542 | 0.354 / 0.354 | 42 / 39 |
- a: rising in both tests, variety back to 2.27, entropy 0.10. Left alone.
- **b: sft 0.1 -> 0.3.** Why: no gain in 5 rounds, pass 0.617 -> 0.588 -> 0.576 and done 0.842 -> 0.820 -> 0.803 in rounds 4-6. Right answers are shorter than average, so a stronger pull to them should give shorter, finished answers. Entropy 0.16 leaves room. Back to 0.1 if entropy < 0.09, variety < 1.8 for two rounds, or the test after round 10 falls by more than 0.04.

## 31 Dec, about 08:19 - check, no changes
Both RUNNING, no alarms, watcher running. b has sft 0.3 (seen 08:04), so round 7 or 8 is the first with it.
- a rounds 11-13: pass 0.691, 0.684, 0.650; done 0.918, 0.916, 0.930; tokens 475 -> 427; entropy 0.105; variety 2.08. Longer answers of round 9 have gone back. all0+all1 was 0.641 in round 12 (limit 0.6), 0.547 in round 13: if it stays high, lower easy_share after the next test.
- b rounds 7-8: pass 0.629, 0.633 (0.576 in round 6); done 0.861, 0.838; entropy 0.185; variety 2.2. Too early to credit sft.
- Next tests: a after round 15, b after round 10.

## 31 Dec, about 08:40 - new tests, no changes
| Test | right | new | known | cut at 1024 |
|---|---|---|---|---|
| a round 15 | 0.574 (round 10: 0.616) | 0.619 (0.667) | 0.417 (0.438) | 28 (26) |
| b round 10 | 0.528 (round 5: 0.500) | 0.554 (0.542) | 0.438 (0.354) | 32 (39) |
- a fell by 9 of 216 puzzles, at the edge of chance, and the training rounds do not show it: pass 0.717 and done 0.938 are the best so far. But it is the first test fully under lr 3e-5 and sft 0.05, and variety was 1.88 in round 16. One test is not two, so no change yet.
- **Set in advance for a:** if the test after round 20 is again 0.576 or lower, or variety is < 1.8 for two rounds: rollback to round 10, lr 2e-5, sft 0.1. The loop itself goes back at 0.536 or lower.
- b: fewer cut answers and +6 puzzles since sft 0.3. Direction as hoped, size within chance. Kept.

## 31 Dec, about 08:49 - check, no changes
Both RUNNING, no alarms, watcher running.
- a round 16: pass 0.713, done 0.918, entropy 0.095, variety 1.88 (limit 1.8), all0+all1 0.625 (limit 0.6; rounds 12-16: 0.641, 0.547, 0.516, 0.484, 0.625). Waiting for the test after round 20, rule as set at 08:40.
- b round 11: best so far: pass 0.674, done 0.920 (0.840 in round 10); entropy 0.185, variety 2.44 in round 12. sft 0.3 is not narrowing it.

## 31 Dec, about 09:19 - check, no changes, both tests running
Both RUNNING, no alarms, watcher running. a finished round 20, b round 15; their tests decide the next step.
- a rounds 17-20: pass 0.744, 0.668, 0.711, 0.719; done up to 0.955 (its best); entropy 0.116; variety 2.00, 2.17, 2.05, 1.89.
- b rounds 12-15: pass 0.654, 0.646, 0.684, 0.682; done 0.879, 0.893, 0.854, 0.869; entropy 0.164; variety down from 2.44 to 1.95 and 1.92 in rounds 14-15 (limit 1.8).

## 31 Dec, about 09:25 - new tests; a easy_share 0.1 -> 0.04, b lr 4e-5 -> 6e-5
| Test | right | new | known | cut at 1024 |
|---|---|---|---|---|
| a rounds 5 / 10 / 15 / 20 | 0.597 / 0.616 / 0.574 / 0.611 | 0.649 / 0.667 / 0.619 / 0.661 | 0.417 / 0.438 / 0.417 / 0.438 | 26 / 26 / 28 / 24 |
| b rounds 5 / 10 / 15 | 0.500 / 0.528 / 0.519 | 0.542 / 0.554 / 0.542 | 0.354 / 0.438 / 0.438 | 39 / 32 / 27 |
- a: 0.611 is above 0.576, so no rollback. Mean of the four tests 0.600: a clear step over the start (0.551), but flat since round 5.
- **a: easy_share 0.1 -> 0.04.** 38-48% of the puzzles in rounds 15-20 were all right and taught nothing; 6 of 64 were drawn from the solved pool. Now 2, so 4 more fresh puzzles a round. Back to 0.1 if known falls under 0.375.
- **b: lr 4e-5 -> 6e-5**, the one raise the guide allows: kl under 0.001 in rounds 4-15, no alarms, test not fallen beyond chance. Back to 4e-5 if entropy < 0.09, kl > 0.01, variety < 1.8 for two rounds, or the test falls under 0.48.

## 31 Dec, about 09:37 - a variety 1.78 in round 22, one round
Knobs of 09:25 have arrived (b lr 6e-5, a easy_share 0.04). No alarms.
- a round 22: pass 0.756 (its best), done 0.932, entropy 0.102, variety 1.78 (line 1.8). If round 23 is under 1.8 too: a lr back to 2e-5.
- b round 17: pass 0.689 (its best), done 0.885, entropy 0.157, kl 0.0003, variety 2.16.

## 31 Dec, about 09:46 - overfitting check (asked by the owner), test_now sent to a and b
- No test puzzle id was trained on (a 1,340 and b 1,050 different training puzzles used). The ids cannot rule out the same puzzle under another name. 168 of the 216 test puzzles are of 12 "x_" types that training never uses by name.
- a: new types 0.565 -> mean 0.649 over four tests (+14 puzzles of 168); known types 0.500 -> 0.427 (-3.5 of 48, within chance). Overfitting would show the opposite.
- b: new 0.542 -> 0.546, known 0.354 -> 0.410: no gain on new types, no loss either.
- Warning sign: training pass rises (a 0.645 -> 0.726, b 0.587 -> 0.682, first five against last five rounds) while the tests are flat (a since round 5, b throughout). Part of it is the pool of solved puzzles, which is empty in round 1.
- We choose settings and checkpoints on the same 216 puzzles, so the best score is a little too good. Judge by the mean of several tests, not by the highest.
- test_now stays 1 in knobs/ (runs once). For another test send 2.

## 31 Dec, about 09:49 - check, no changes
Both RUNNING, no alarms, watcher running. The extra tests are not in yet (last uploads are from before the request reached the sessions).
- a round 23: pass 0.709, done 0.943, entropy 0.098, variety 2.12: the 1.78 of round 22 was a single round, so lr stays 3e-5.
- b round 18: pass 0.680, done 0.918, entropy 0.150, kl 0.0004 at lr 6e-5, variety 2.33. Most common opening 0.113, its highest so far (limit 0.3).

## 31 Dec, about 09:58 - extra test of b (round 19)
b: right 0.528, new 0.548, known 0.458, no alarms, no changes. Same level as rounds 10 and 15 (0.528, 0.519) while training pass rose to 0.699: the training gains do not reach new types, but nothing is lost either. easy_share 0.1 now shows in b's control.json: that is its default written out, not a change.
a round 24: pass 0.750, variety 1.84. Its extra test is still to come.

## 31 Dec, about 09:59 - extra test of a (round 24), overfitting check done
a: right 0.597, new 0.655, known 0.396, no alarms, no changes. New types hold (0.649, 0.667, 0.619, 0.661, 0.655); no overfitting to the training types. Known types were 0.396-0.438 in all five later tests against 0.500 at the start: about 4 of 48 puzzles, each time within chance, but always on the same side. easy_share goes back to 0.1 if known falls under 0.375.

## 31 Dec, about 10:13 - test of b (round 20), no changes
b: right 0.523, new 0.565 (its best, +4 puzzles over the start), known 0.375 (0.458 one round earlier: 4 of 48 puzzles moved in one round, so known alone says little). done in the test 0.843. Rounds 10-20 all 0.519-0.528: flat. lr 6e-5 stays: kl 0.0007, entropy 0.154, variety 2.02, no alarms. Judge it at round 25.
a round 25: pass 0.750, done 0.969 (its best), variety 1.98; test to come.

## 31 Dec, about 10:14 - test of a (round 25); a back to lr 2e-5 and sft 0.1
a: right 0.574, new 0.619, known 0.417, cut answers 0.870 done. No alarms.
- **a: lr 3e-5 -> 2e-5, sft 0.05 -> 0.1**, the values from before 07:30. Why: rounds 5 and 10 (old values) average 0.606, rounds 15, 20, 24, 25 (mine, from round 8-9 on) average 0.589. The gap is within chance, but two hours showed no gain from my values, while training pass rose to 0.750. So the default wins. (My rule of a fall over 0.04 was not strictly met: 0.611 -> 0.574 is 0.037.)
- No rollback: round 10 (0.616) is the highest of six noisy scores, and new types are still above the start (0.619 against 0.565).
- Test answers get longer (448 tokens at the start, 524 now) while training answers do not (423 -> about 430): what it learns about being brief does not reach new types.

## 31 Dec, about 10:19 - check, no changes
Both RUNNING, no alarms, watcher running. No new tests. a's return to lr 2e-5 / sft 0.1 is not in its last upload yet (that upload still shows 3e-5 / 0.05).
- a: no round after 25 yet; variety 1.98, then 2.22 in round 26. Used 4.1 of 7.4 hours.
- b round 21: pass 0.686, done 0.934 (its best), entropy 0.155, kl 0.0009, clip 0.007, variety 2.11, then 1.92 in round 22. Used 3.7 of 9.1 hours.

## 31 Dec, about 10:49 - check, no changes, both tests running
Both RUNNING, no alarms, watcher running. a is on lr 2e-5 / sft 0.1 since round 27.
- a rounds 27-30: pass 0.762, 0.693, 0.734, 0.752; done 0.965, 0.949, 0.943, 0.969; entropy 0.101; kl 0.0003; variety 1.86-2.17. Test after round 30 is next.
- b rounds 22-25: pass 0.705, 0.691, 0.711, 0.770 (its best, now level with a); done up to 0.949 (its best); entropy 0.146; kl 0.0005; variety 1.92-2.00. Test after round 25 is next and judges lr 6e-5.

## 31 Dec, about 10:55 - test of b (round 25), no changes
b: right 0.537 and new 0.577 are its best so far, known 0.396; done 0.870, 505 tokens. No alarms. New types over the tests: 0.542, 0.542, 0.554, 0.542, 0.548, 0.565, 0.577 - up in both regular tests since lr 6e-5, +6 of 168 puzzles over the start, still within chance. lr 6e-5 stays.

## 31 Dec, about 10:57 - test of a (round 30), no changes
a: right 0.620 and new 0.679 are its best so far, known 0.417; done 0.866. No alarms. First test after lr and sft went back (round 27). Six later tests average 0.598; 0.620 is the top of that range, not yet a new level.
a round 31: pass 0.762, entropy 0.086, newest variety 1.77 (line 1.8), again with a high pass rate. One round, so no change; if the next one is under 1.8 too and the pass rate does not explain it, sft goes to 0.05.

## 31 Dec, about 11:19 - check, no changes
Both RUNNING, no alarms, watcher running. No new tests. (Correction to 10:57: 0.598 is the mean of seven later tests, not six.)
- a rounds 31-33: pass 0.762, 0.756, 0.664; done 0.939; entropy 0.100; variety 1.77 was one round, then 1.94, 2.33, 2.06. sft stays 0.1.
- b rounds 26-29: pass 0.742, 0.719, 0.748, 0.725; done 0.932-0.955; entropy 0.135 (0.146 in round 25, limit 0.09); kl 0.0005-0.0014; variety 1.80-2.22.
- Next tests: b after round 30, a after round 35.

## 31 Dec, about 11:33 - test of b (round 30), no changes
b: right 0.546 (its best), new 0.571, known 0.458, done 0.847. No alarms. Regular tests since lr 6e-5: 0.523, 0.537, 0.546; before: 0.500, 0.528, 0.519. +10 of 216 puzzles over the start: b is improving, slowly. lr 6e-5 stays.
(The watcher printed this test twice. The session's file holds it once; no effect on training or counts.)
a round 35: pass 0.746, done 0.955, entropy 0.095, variety 1.83; test to come.

## 31 Dec, about 11:41 - test of a (round 35); a lr 2e-5 -> 1e-5 for the last part
a: right 0.560 (lowest since the start), new 0.607, known 0.396, done 0.843. No alarms. Round 36: pass 0.756, entropy 0.100, variety 1.83.
- Eight later tests: 0.597, 0.616, 0.574, 0.611, 0.597, 0.574, 0.620, 0.560: scatter without a trend since round 5, while the weights keep moving away (change 0.28 at round 33).
- **a: lr 2e-5 -> 1e-5.** Why: about 1 h 40 min are left; smaller steps at the end let the weights settle, so the last version depends less on the luck of its last rounds. Not a rollback: picking round 30 (0.620) would mostly pick luck.
- For the end: test an average of a's later checkpoints against the single ones, best on puzzles not used so far.

## 31 Dec, about 11:49 - check, no changes
Both RUNNING, no alarms, watcher running. No new tests. a has lr 1e-5 since the end of round 37.
- a rounds 36-37: pass 0.756, 0.762; done 0.955, 0.971 (its best); entropy 0.091; variety 1.88.
- b rounds 31-32: pass 0.730, 0.811 (the best of both sessions); done 0.963, 0.949; entropy 0.142, 0.128 (limit 0.09); variety 1.83, 1.91.
- Next tests: b after round 35, a after round 40.

## 31 Dec, about 12:13 - test of b (round 35), no changes
b: right 0.537, new 0.577, known 0.396 (same three scores as round 25), but done fell to 0.819 (0.847 at round 30, 0.870 at round 25) and answers grew to 549 tokens. Tests since lr 6e-5: 0.523, 0.537, 0.546, 0.537: the rise has stopped for now. No alarms.
- b variety: 1.61 in round 35 only (pass 0.783), 1.91 in round 36; entropy 0.142. lr stays.
- a variety: 1.77 and 1.78 in rounds 38-39, two rounds under 1.8, then 2.08 in round 40. My condition for sft 0.05 also asked for falling entropy; it was 0.102 in both, so no change. pass 0.768, 0.777, 0.730. Test after round 40 to come, the first at lr 1e-5.

## 31 Dec, about 12:17 - ALARM in a: test 0.532 after round 40, automatic rollback to round 30
a: right 0.532, new 0.571, known 0.396, done 0.829. Under the start (0.551). The loop itself went back to round 30 (0.620) and halved lr to 5e-6; confirmed in state.json. RUNNING, 6.2 of 7.4 hours used.
- This looks like real over-training, not only chance: two falls in a row (0.560, 0.532) and 0.532 is far below the mean of the other tests (0.594, sd 0.022). Training pass was at its best then (0.73-0.78).
- Where: test answers grow (448 tokens at the start, 518 at round 30, 534 at round 40) and more are cut (26, 29, 34, 37). Longer in all 12 new types; most new cuts in x_coins (1 -> 5).
- My lr changes did not prevent it: lr was 2e-5 from round 27 and 1e-5 from round 38.
- knobs/a.json now says lr 5e-6, to match what the loop set. No further change: at 5e-6 the weights stay close to round 30 for the last hour.
- **Set in advance for b**, which shows the same signs (test answers 505 -> 549 tokens, done 0.870 -> 0.819): if its test after round 40 is 0.519 or lower, rollback to round 30 and lr 4e-5.

## 31 Dec, about 12:19 - check, no changes
Both RUNNING, watcher running, no alarm after the rollback of a at 12:12.
- a: lr 5e-6 seen in control.json, continues from it-030. 6.2 of 7.4 hours used at round 40, so it ends about 13:20. Copies of it-030, it-020 and it-010 are also in live/a of this session (this container is temporary; Kaggle keeps the originals).
- b: round 36 is the last one uploaded; test after round 40 decides on its rollback rule (0.519 or lower). 5.6 of 9.1 hours used.

## 31 Dec, about 12:41 - b lr 6e-5 -> 4e-5
- **b: lr 6e-5 -> 4e-5.** The rule of 09:25 is met: variety under 1.8 for two rounds (1.78 in round 39, 1.69 in round 40). Entropy 0.147 -> 0.115 in the same rounds. Part of it is a high pass rate (0.811, 0.822: the best yet), but a showed the same picture before its test fell.
- The rule of 12:17 stands: test after round 40 at 0.519 or lower means rollback to round 30.
- a rounds 41-42 (from round 30, lr 5e-6): pass 0.738, 0.760; done 0.979, 0.965; entropy 0.098; kl 0.0001. No alarms.

## 31 Dec, about 12:49 - check; test of b (round 40), no rollback
Both RUNNING, no new alarms.
- b: right 0.537, new 0.577, known 0.396, done 0.829, 527 tokens. Above 0.519, so no rollback. Rounds 25, 35 and 40 have the same three scores; answer lengths and cut answers differ (505, 549, 527 tokens), so they are separate tests with equal totals. Flat since round 25. lr 4e-5 has arrived; variety back to 1.98 in round 41.
- a: round 43 (from round 30, lr 5e-6): pass 0.777, entropy 0.088, variety 1.80 in round 43 and 1.72 in round 44. 6.75 of 7.37 hours used. Correction: the 1.72 reported for round 43 at 12:43 belongs to the answers of round 44.

## 31 Dec, about 13:06 - test of a (round 45), no changes
a: right 0.611, new 0.661, known 0.438, done 0.870, 504 tokens. Back at the level of rounds 5-30 (mean 0.598); the rollback to round 30 with lr 5e-6 worked. Not a gain over round 30 (0.620): 2 puzzles apart. No new alarms.
- a variety 1.72, 1.77, 1.75 in rounds 44-46 with pass 0.76-0.80, entropy 0.089-0.100, kl 0.0000: left alone, the session is about to end.
- b variety: 1.58 in round 42, 1.83 in round 43, so the condition for sft 0.1 (two rounds under 1.8) is not met. Most common opening 0.129, 0.139: the highest so far, limit 0.3. Round 42: pass 0.799, entropy 0.146, kl 0.0002.

## 31 Dec, about 13:11 - why seen types do not improve (owner asked); new balanced score
- **Cause: GRPO hardly practises the seen types.** The 48 "known" test puzzles are arith, blood, calendar, coding, direction, scheduling, seating, series. None of the 72 types in line-data/train.jsonl (6819 puzzles) has these names. By wording: coding 0 matching training puzzles, direction about 21, scheduling about 15 (rough word search).
- a, start -> round 40, right: seating 3 -> 1 of 7, scheduling 2 -> 1 of 7, coding 2 -> 1 of 6, blood 3 -> 2 of 6, arith 8 -> 7 of 9. Cut at 1024 tokens among known: 11 -> 17 (b 16 -> 17), nearly all in scheduling, seating, coding. Small counts, so rough.
- **Metric:** "right" is 168 new + 48 known puzzles, so 78% of it is new types. The loop picks its best round by it. From now on also judged by balanced = (new + known) / 2:
  a: start 0.533, r10 0.552, r15 0.518, r20 0.549, r24 0.525, r25 0.518, r30 0.548, r35 0.501, r40 0.484, r45 0.549. b: start 0.448, r10 0.496, r19 0.503, r20 0.470, r25 0.487, r30 0.515, r35 0.487, r40 0.487.
  So a's rounds 10, 20, 30, 45 are equal, and a's gain over the start is only about 0.016 by this score.
- **Time:** the running sessions cannot get real extra time. The notebook stops the loop itself at its planned hours + 0.3 h, fixed when it started, about 0.45 h after the loop's own limit. relay.py unchanged.
- Fix needs a new run: training puzzles of the eight seen types (not the test ones), shorter answers, best round chosen by the balanced score. GPU quota: 30 h a week, 18.7 h used, 5.3 h reserved, about 6.0 h free until 2 Jan 05:30 IST.
- b round 44: pass 0.799, entropy 0.136, variety 1.67 (one round). No change.

## 31 Dec, about 13:20 - check; b sft 0.3 -> 0.1
Both RUNNING, watcher running, no new alarms, no new tests.
- **b: sft 0.3 -> 0.1** (its original value). The undo rule is met: variety under 1.8 two rounds running (1.67 in round 44, 1.61 in round 45). Entropy 0.136, 0.147, so no collapse; most common opening 0.107.
- a: rounds 46-47 pass 0.795, 0.764; entropy 0.102; 7.28 of 7.37 hours used, last rounds and final test to come.
- Owner asked to start a new run or not (seen types added, about 5.5 GPU hours): no answer yet, nothing started.

## 31 Dec, about 13:32 - a has ended normally; test of b (round 45)
**a: COMPLETE** after 9.31 h, 48 rounds, no failed stage, one alarm in total (rollback at 12:12). Weights of rounds 5, 10, ... 45 and 48 are in the notebook's private output.
- Final test (round 48): right 0.620, new 0.685 (its best), known 0.396, done 0.861; balanced 0.540. Ties round 30 on right (0.620). Rounds 45 and 48 both come from round 30 at lr 5e-6: the three average right 0.617, new 0.675, known 0.417, balanced 0.546.
- Start for comparison: 0.551, 0.565, 0.500; balanced 0.533.
**b** round 45: right 0.532, new 0.554, known 0.458, done 0.838, 551 tokens; balanced 0.506 (best 0.515 at round 30). No alarms, no change. Round 46: pass 0.727, entropy 0.128, variety 2.12. This test ran before sft 0.1 could matter.
- watch.py: reports an ended session once.

## 31 Dec, about 13:49 - check, no changes
a COMPLETE, b RUNNING, watcher running (restarted at 13:32 after this container restarted; Kaggle was not affected). No alarms, no new test.
- b rounds 47-48: pass 0.797, 0.855 (highest of both sessions); done 0.979, 0.943; entropy 0.129, 0.126; variety 1.78, 1.61. Two rounds under 1.8, but entropy is steady and lr and sft are already at their original values, so no change.
- After the round 50 test: 0.519 or lower means rollback to round 30; above it but entropy under 0.09 means lr 2e-5.
- b has used 7.14 of 9.11 training hours. New run: still no answer from the owner, nothing started.

## 31 Dec, about 14:07 - test of b (round 50), no changes
b: right 0.556 (its best), new 0.595 (its best), known 0.417, done 0.838, 523 tokens; balanced 0.506 (best 0.515 at round 30, start 0.448). No alarms. Above 0.519, so no rollback.
- Tests since round 25: 0.537, 0.546, 0.537, 0.537, 0.532, 0.556. Two puzzles more than round 30: within chance.
- Rounds 49-50: pass 0.791, 0.770; entropy 0.135, 0.127; variety 1.73, 1.72 (four rounds under 1.8, not falling further); most common opening 0.057.

## 31 Dec, about 14:19 - check, no changes
b RUNNING, watcher running, no alarms, no new test. Round 51: pass 0.809, done 0.951, entropy 0.150 (round 52 so far 0.121). Variety 1.70 in round 51, 1.86 in round 52. 7.56 of 9.11 training hours used. New run: not started, no answer yet.

## 31 Dec, about 14:43 - test of b (round 55): its best by far; no changes
b: right 0.606, new 0.637, known 0.500, done 0.852; **balanced 0.568, the best of both sessions** (a: 0.552 at round 10, 0.548 at round 30). No alarms.
- Same puzzles compared: against b's start 37 gained, 14 lost (p 0.002); against round 50 24 gained, 13 lost (p 0.10); against a round 30 24 only b, 27 only a (p 0.78: equal). The gain over the start is solid; the jump since round 50 may partly be luck.
- Spread over many types, not one: against round 50 x_painted, x_circle_out, x_bulbs, x_skyline, x_stack +2 each, blood +2; x_coins -3, x_handshakes -2.
- Weights of round 55 are saved (Kaggle, and live/b here). The loop itself now goes back to round 55 if a later test is under 0.525. This replaces the 0.519 rule.
- Rounds 54-55: pass 0.857, 0.785; entropy 0.132, 0.107; variety 1.58, 1.80. lr 4e-5 stays (halve if entropy < 0.09).

## 31 Dec, about 14:49 - check, no changes
b RUNNING, watcher running, no alarms, no new test. Round 56: pass 0.807, done 0.957, entropy 0.124 (0.107 in round 55), variety 1.59. The loop has round 55 (0.606) as its best. 8.19 of 9.11 training hours used; next test after round 60. New run: not started, no answer yet.

## 31 Dec, about 15:19 - check, no changes
b RUNNING, watcher running, no alarms; round 60 test in progress. 8.65 of 9.11 training hours used.
- Rounds 57-60: pass 0.840, 0.844, 0.814, 0.779; entropy 0.141, 0.116, 0.135, 0.136; variety 1.47, 1.56, 1.56, 1.62 (guard limit: under 1.5 twice running, not met); most common opening under 0.08. New run: not started, no answer yet.

## 31 Dec, about 15:26 - test of b (round 60) fell; rollback to round 55, lr 5e-6
b: right 0.528, new 0.565, known 0.396, done 0.824, 554 tokens; balanced 0.481. No alarm: the loop's own limit is 0.525. Round 61: pass 0.881 (highest yet), entropy 0.128, variety 1.56.
- Same picture as a before its rollback: training pass at its highest while the test falls and answers grow. So 0.606 at round 55 was either partly luck or lost to over-training since.
- **b: rollback to round 55 and lr 4e-5 -> 5e-6**, both together because only about 13 minutes of training are left. The final test then measures weights very close to round 55, the same second look that a's rounds 45 and 48 gave for its round 30.
- Nothing is lost: rounds 55 and 60 stay saved.

## 31 Dec, about 15:46 - new run, session c (owner said "Start it")
**The official metric is in the kit (kit/evaluate.py):** objective = seen^0.3 x harder^0.3 x unseen^0.4. "harder" are the h_ types. Seen and harder are 60% of the score. By it (test puzzles pooled per split): a start 0.529, r10 0.522, r20 0.520, r30 0.509, r40 0.453, r45 0.517; b start 0.423, r30 0.493, r50 0.483, r55 0.551. So a's GRPO did not beat its start; earlier advice based on "right" is replaced by this. Seen has 20 and harder 28 test puzzles, so these numbers are rough.
- c starts from a's round 30 (best unseen, 0.66-0.69 in three tests). GRPO only, 5.3 h planned, stopped by Kaggle at 5.75 h.
- newrun/gen.py: 2304 new puzzles of the eight seen types, easy and harder form, none equal to a test puzzle. newrun/check.py, a separate solver, agrees with all the seating, scheduling, blood and direction puzzles and the harder calendar ones, and with every official answer it can read. arith, coding, series and easy calendar rest on the generator's own calculation.
- Training set: those plus the 3929 old puzzles a did not use; about 56% of each round is seen types.
- Test: the same 216 puzzles plus 80 new held-out seen/harder ones. Best round and automatic rollback use the official metric. "right", "new", "known" stay comparable with a and b.
- A right answer over 700 tokens counts a little less (0.7 at 1024 tokens).
- Guard and variety probe start with the session. No shell commands from outside. Settings of c go through knobs/a.json. Copies: private data set live-c.
- Data sets line-data-c, start-d and notebook line-c are private.
- b: rollback to round 55 confirmed (alarm 10:01:51 UTC, "manual rollback to 55").

## 31 Dec, about 15:49 - check, no changes
- b RUNNING: round 63 trained from round 55 (pass 0.826, entropy 0.129, kl 0.0000); final test in progress, then it ends.
- c submitted 15:44, still queued (Kaggle sends an empty status); no live-c data set yet, as expected. Watcher and the 30-minute checks now cover b and c.

## 31 Dec, about 15:56 - b has ended normally; c is running
**b: COMPLETE** after 9.33 h, 63 rounds, no failed stage; its one alarm was my rollback. Rounds 5, 10, ... 60 and 63 are in the notebook's private output.
- Final test (round 63, one round at lr 5e-6 from round 55): right 0.602, new 0.631, known 0.500, done 0.856, 522 tokens. Round 55: 0.606, 0.637, 0.500. So round 55 holds. Limits of this check: the weights are almost the same and so are the 216 puzzles, so luck with this puzzle set is not ruled out.
- Official metric, round 55: 0.551, the best of a and b (a start 0.529, a round 45 0.517, a round 30 0.509). The seen/harder split of the final test is not in the log.
- **Best version for now: b round 55** (or 63, about equal).
**c: RUNNING** since about 15:52, setting up. First test expected about 16:20.

## 31 Dec, about 16:17 - c works: start test
c, start (a's round 30 weights), 296 puzzles: official metric 0.525 (seen 0.500, harder 0.397, unseen 0.673). On the 216 old puzzles: right 0.620, new 0.673, known 0.438, the same as a's round 30 (0.620, 0.679, 0.417). New held-out puzzles: seen 0.525, harder 0.375, close to the official ones (0.45, 0.39 for a round 30), so their difficulty fits.

## 31 Dec, about 16:44 - c: first round trained, no changes
Round 1: pass 0.551, all wrong 0.22, all right 0.25, done 0.824, 549 tokens, kl 0.0006, entropy 0.099, clip 0.004, mismatch 0.004-0.009, no alarms. More puzzles teach something than late in a and b (pass 0.75-0.88 there). The first training took 15 min because it compiles once (b: 16 min); writing the answers takes about 9 min (longer answers), so expect about 20-25 rounds in all, not 32. Most common opening 0.227, 0.197 (guard limit 0.3 twice running).

## 31 Dec, about 17:06 - c rounds 2-4, watched, no changes
Pass 0.578, 0.531, 0.594; done 0.807, 0.783, 0.855; entropy 0.098-0.110; kl under 0.001; no alarms. The watcher flagged the answers written for round 5: most common opening 0.27 (rounds 1-4: 0.20-0.24; a and b never passed 0.14), variety 1.67 (before 2.00-2.23). One round, under the limits so far (opening 0.3; variety 1.8 matters if the test does not rise). Cause not known: could be the similar wording of the new puzzles or real converging. Plan: if round 6 is also under 1.8 and the round 6 test has not risen, or the opening passes 0.3, lr 2e-5 -> 1e-5. Way back: lr 2e-5.

## 31 Dec, about 17:34 - c round 6 test, no changes
Official metric on all 296 puzzles: 0.553 (start 0.525). Seen 0.600 (0.500), harder 0.412 (0.397), unseen 0.649 (0.673). In puzzles: seen 36 of 60 (30), harder 28 of 68 (27), unseen 109 of 168 (113). All within chance.
- On the 216 old puzzles only: 0.516 (start 0.521), under b round 55 (0.551). The gain comes from the 40 new held-out seen puzzles. b was never tested on the 80 new ones, so 0.553 and b's 0.551 cannot be compared.
- Variety rounds 6-7: 1.91, 1.98; most common opening 0.197, 0.268. Neither condition for lr/2 is met, so lr stays 2e-5. The watcher's opening limit is now 0.3, like the guard; c started at 0.23.

## 31 Dec, about 17:50 - c: lr 2e-5 -> 1e-5
Reason: the most common opening rose three rounds running, 0.197, 0.268, 0.281, 0.336 (rounds 6-9), past the 0.3 limit set at 17:06 and in the guide ("answers are converging: lr/2"). Variety 1.91, 1.98, 1.92, 1.89; entropy 0.106 and kl 0.0003 are normal. Round 8: pass 0.562, done 0.803, no alarms.
Way back: lr 2e-5 if the opening stays under 0.25 for two rounds and the round 12 test has not fallen. Note: if round 10 is over 0.3 too, guard.py halves once more, to 5e-6; then decide whether to put 1e-5 back.
- lr 1e-5 sent 12:19 UTC. Check on the 296 fixed test puzzles: the most common opening ("let's break down the") was used 43 times at the start and 42 at round 6, so up to round 6 there was no narrowing on the test. The rise in rounds 7-9 is not covered yet; look again at the round 12 test.

## 31 Dec, about 18:17 - the owner asked to end c
- c trained 11 rounds, no alarms. state=pause sent 12:46 UTC through knobs/a.json (stop is refused by the relay on purpose). Kaggle's API needs a session number to cancel and does not give it for a running notebook, so ending it fully takes the "Stop" button on Kaggle. If nobody presses it, it ends by itself at about 21:30 IST and uses about 3 more GPU hours.
- Tests of c, official metric: start 0.525, round 6 0.553 (296 puzzles). On the 216 puzzles shared with a and b: 0.521, 0.516. Pass rate rounds 1-11: 0.551 0.578 0.531 0.594 0.611 0.576 0.570 0.562 0.541 0.535 0.535. Common opening rounds 10-12: 0.197, 0.291, 0.344.
- Result: c did not beat b round 55 (0.551 on the 216). Best version of all three: **b round 55**.
- Weights of c rounds 6 and 11 are in the private data set live-c.

## 31 Dec, about 18:30 - c's last test, after round 12
The pause arrived after round 12 had trained; the test due then still ran. Official metric 0.556 on 296 puzzles (start 0.525, round 6 0.553): seen 38 of 60 (30 at the start), harder 28 of 68 (27), unseen 106 of 168 (113). On the 216 shared puzzles 0.539 (start 0.521, round 6 0.516), under b round 55 (0.551). Seen rose and unseen fell at both tests; each step is within chance. The Kaggle session still runs, paused.
