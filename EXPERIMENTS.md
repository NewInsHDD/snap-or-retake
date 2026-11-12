# Experiment log

It is already at the root of your repository; fill it in as you go.

**What counts as a step.** One change to the data handling, the network, the
training or the prediction, applied on top of the previous step, with the
reason you expected it to help. Another seed, a rerun or the same change twice
is not a step. An ensemble counts once, however many models are in it.

**What counts as an improvement.** The out-of-fold RMSE of the four
`group_strict` folds (the four `*_val.csv` files pooled, `eval_ok` rows) is
lower than the step before. The leaderboard does not count here.

The signature needs at least four steps that improved, in one chain from the
reference to your selected submission. Steps that did not help stay in the
table, marked "no", and the next step builds on the last one that did.

| # | change | why I expected it to help | config | fold 0 | fold 1 | fold 2 | fold 3 | out-of-fold | kept? |
|---|---|---|---|---|---|---|---|---|---|
| 0 | reference (course-provided CV results) | Starting baseline | `configs/reference.yaml` | 0.1691 | 0.1840 | 0.2299 | 0.1781 | 0.1940 | yes |
| 1 | learning rate 2e-3 -> 1e-3; other settings unchanged | Smaller updates could make optimization more stable and improve generalization | `configs/lr1e-3.yaml` | 0.1791 | 0.1890 | 0.2340 | 0.1821 | 0.1993 | no |
| 2 | | | | | | | | | |
| 3 | | | | | | | | | |
| 4 | | | | | | | | | |

**Step 1 result:** Reducing the learning rate did not improve validation: pooled
RMSE was 0.1993 on 1,794 scoreable photographs, versus the supplied reference's
0.1940. All four folds scored worse than the reference. Do not keep this change;
the next experiment should build on the reference learning rate of 2e-3.

Scores for step 1 were computed from the four saved `models/lr1e-3/*_val.csv`
files, filtering to `eval_ok == 1` and pooling squared errors across all rows.
Row 0 contains the course-provided reference results, not a local four-fold
rerun: only the reference's full-training checkpoint is currently saved here.

**Selected submission:** step __, `submissions/<file>.csv`, public RMSE ____,
checkpoint `<path or link>`.

