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
| 2 | image_size 768 -> 1024; other settings unchanged | Preserve fine text and blur detail lost when resizing | `configs/resolution1024.yaml` | 0.1748 | 0.1699 | 0.2164 | 0.1744 | 0.1870 | yes |
| 3 | | | | | | | | | |
| 4 | | | | | | | | | |

**Step 1 result:** Reducing the learning rate did not improve validation: pooled
RMSE was 0.1993 on 1,794 scoreable photographs, versus the supplied reference's
0.1940. All four folds scored worse than the reference. Do not keep this change;
the next experiment should build on the reference learning rate of 2e-3.

Scores for step 1 were computed from the four saved `models/lr1e-3/*_val.csv`
files, filtering to `eval_ok == 1` and pooling squared errors across all rows.
Row 0 contains the course-provided reference results, not a local four-fold
rerun. The reference learning rate remains 2e-3.

**Step 2 result (2026-11-18):** Increasing grayscale input resolution to
1024 px reduced pooled RMSE to 0.187023 on the same 1,794 scoreable images,
versus the supplied reference's 0.1940 (about 3.6% lower). Keep this change;
the validated chain is reference -> step 2. Row 1 remains rejected.

All four full runs used seed 42, batch size 32 and 12 epochs, keeping the last
epoch. Only `data.image_size` changed; the four `group_strict` folds, model,
training settings and 1024 px resize cache stayed the same. Full run outputs
are in `models/resolution1024_20261118/` and logged to W&B under that group.

Reproduce the full experiment:

```bash
docker compose run --rm dev python scripts/sanity.py --config configs/resolution1024.yaml
docker compose run --rm dev bash -c 'for k in 0 1 2 3; do python -m src.train --fold $k --config configs/resolution1024.yaml --out models/resolution1024_20261118 || exit; done'
docker compose run --rm dev python scripts/oof.py models/resolution1024_20261118
docker compose run --rm dev bash -c 'python -m src.predict models/resolution1024_20261118/smallcnn_1024_fold?_seed42.pt --out submissions/resolution1024_20261118_folds.csv'
docker compose run --rm dev python scripts/check_submission.py submissions/resolution1024_20261118_folds.csv
```

**Current submission:** `submissions/resolution1024_20261118_folds.csv`,
the per-image mean of the four fold models. Uploaded manually; public RMSE
**0.21037**, reported on 2026-11-18. The OOF score evaluates individual held-out fold models, not a
separate out-of-fold estimate of their test-time ensemble.

**Public leaderboard results (reported 2026-11-18):** Step 1 (learning rate
1e-3) scored **0.22450**; step 2 (1024 px) scored **0.21037**. Keep/reject
decisions above use out-of-fold RMSE, rather than the public leaderboard.

**Selected final submission:** not chosen yet.
