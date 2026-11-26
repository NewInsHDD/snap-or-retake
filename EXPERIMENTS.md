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
| 3 | frozen ImageNet ResNet-18 on step 2 inputs | Transfer pretrained visual features to the small dataset | `configs/resnet18_frozen1024.yaml` | 0.1792 | 0.1790 | 0.1835 | 0.1792 | 0.1804 | yes |
| 4 | fine-tune ResNet-18 final block on step3 inputs | Adapt high-level pretrained features to OCR usability | `configs/resnet18_lastblock1024.yaml` | 0.1439 | 0.1400 | 0.1547 | 0.1404 | 0.1454 | yes |
| 5 | fine-tune ResNet-18 last two stages on step4 inputs | Adapt mid-level features as well as the final stage | `configs/resnet18_lasttwo1024.yaml` | 0.1330 | 0.1368 | 0.1497 | 0.1354 | 0.1395 | yes |
| 6 | fine-tune ResNet-18 last three stages on step5 inputs | Adapt earlier text/blur features while keeping stem and layer1 fixed | `configs/resnet18_lastthree1024.yaml` | 0.1226 | 0.1327 | 0.1466 | 0.1351 | 0.1357 | yes |
| 7 | fine-tune the entire ResNet-18 encoder on step6 inputs; FP16 | Adapt stem and layer1 features as well as the later stages | `configs/resnet18_all1024.yaml` | 0.1300 | 0.1368 | 0.1402 | 0.1388 | 0.1370 | no |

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
was **0.21037** on 2026-11-18. The OOF score evaluates individual held-out fold models, not a
separate out-of-fold estimate of their test-time ensemble.

**Public leaderboard results (2026-11-18):** Step 1 (learning rate
1e-3) scored **0.22450**; step 2 (1024 px) scored **0.21037**. Keep/reject
decisions above use out-of-fold RMSE, rather than the public leaderboard.

**Step 3 result (2026-11-19):** Frozen ImageNet ResNet-18 reduced OOF RMSE
to **0.180420**, versus step 2's 0.187023 (about 3.5% lower). Keep this change;
the validated chain is reference -> step 2 -> step 3. The main gain is on
fold 2; the other three folds are slightly worse than step 2.

Keep the 1024 px grayscale input, safe augmentation, fixed folds, seed 42,
batch size 32, optimizer and 12-epoch schedule. Replace SmallCNN with
`ResNet18_Weights.IMAGENET1K_V1`, frozen encoder/BatchNorm, mean/max pooling
and a trainable linear head. Gray is repeated into three channels internally
and uses the weights' fixed ImageNet normalization. Encoder microbatch 2
limits GPU memory while the effective training batch remains 32. Last-epoch
weights were used; no best-epoch selection.

All four checkpoints and validation CSVs were saved before the last W&B
upload was interrupted (there was an internet issue during training). Scoring and submission generation were recovered
from those artifacts without retraining. Each checkpoint reproduced sampled
stored validation predictions; fold coverage, labels and source hashes were
verified. Training logs show a late validation plateau, with final scores
within 0.0003 of their best epochs.

Reproduce the full experiment:

```bash
docker compose run --rm -e TORCH_HOME=/workspace/.cache/torch dev python scripts/sanity.py --config configs/resnet18_frozen1024.yaml --steps 2000
docker compose run --rm -e TORCH_HOME=/workspace/.cache/torch dev bash -c 'for k in 0 1 2 3; do python -m src.train --fold $k --config configs/resnet18_frozen1024.yaml --out models/resnet18_frozen1024_20261119 || exit; done'
docker compose run --rm dev python scripts/oof.py models/resnet18_frozen1024_20261119
docker compose run --rm dev bash -c 'python -m src.predict models/resnet18_frozen1024_20261119/resnet18_frozen_1024_fold?_seed42.pt --out submissions/resnet18_frozen1024_20261119_folds.csv'
docker compose run --rm dev python scripts/check_submission.py submissions/resnet18_frozen1024_20261119_folds.csv
```

**Step 3 submission:** `submissions/resnet18_frozen1024_20261119_folds.csv`,
averaging the four final fold models. All 1,628 rows passed the submission
checker. Public RMSE was **0.20570** on 2026-11-19; no final submission selected.
The OOF score evaluates held-out fold models, not a separate ensemble score.

**Selected final submission:** not chosen yet.

**Step 4 (2026-11-19):** Final-block fine-tuning, ImageNet IMAGENET1K_V1; same gray1024 inputs, normalization and pooling as step3. Earlier blocks and all BatchNorm statistics frozen; final block LR2e-5, head LR2e-3, encoder microbatch2, batch32, seed42, 12epochs, last epoch kept. Fresh ImageNet initialization as in step3, not additional training on step3 checkpoints. OOF 0.145403 versus step3 0.180420; keep. Full outputs: models/resnet18_lastblock1024_20261119.

**Step 4 submission:**
`submissions/resnet18_lastblock1024_20261119_folds.csv`, the per-image mean
of the four final fold models. All 1,628 rows passed the submission checker
and an independent check of IDs/order, uniqueness and finite values in [0,1].
The full run and W&B uploads completed normally. Public RMSE was **0.16477** on 2026-11-19 after manual upload.

Step 4 lowers pooled RMSE by about 19.4% versus step 3 and improves all four
folds. The validated chain is reference -> step 2 -> step 3 -> step 4.
Fold 0 shows some late overfitting, but the predetermined last epoch is kept
for every fold; no best-epoch selection was used.

Reproduce step 4 training with `configs/resnet18_lastblock1024.yaml` and
`--out models/resnet18_lastblock1024_20261119` for folds 0,1,2,3. Generate the CSV:

```bash
docker compose run --rm dev bash -c 'python -m src.predict models/resnet18_lastblock1024_20261119/resnet18_lastblock_1024_fold?_seed42.pt --out submissions/resnet18_lastblock1024_20261119_folds.csv'
docker compose run --rm dev python scripts/check_submission.py submissions/resnet18_lastblock1024_20261119_folds.csv
```

**Step 5 (2026-11-20):** Last-two-stage fine-tuning, ImageNet IMAGENET1K_V1; same gray1024 inputs, normalization and pooling as step4. Stem/layer1/layer2 and all BatchNorm statistics frozen; layer3/layer4 LR2e-5, head LR2e-3, encoder microbatch2, batch32, seed42, 12epochs, last epoch kept. Fresh ImageNet initialization as in step4, not additional training on step4 checkpoints. OOF 0.139482 versus step4 0.145403; keep. Full outputs: models/resnet18_lasttwo1024_20261120.

**Step 5 submission:** `submissions/resnet18_lasttwo1024_20261120_folds.csv`,
averaging the four final fold models. All 1,628 rows passed the submission
checker and independent ID/order/range/hash checks. All full runs and W&B
uploads completed normally. Public RMSE was **0.15292** on 2026-11-20 after manual upload.

Step 5 improves all four folds and reduces pooled RMSE by about 4.1% versus
step 4. The validated chain is reference -> step 2 -> step 3 -> step 4 -> step 5.
Reproduce training with `configs/resnet18_lasttwo1024.yaml` for folds 0,1,2,3
and `--out models/resnet18_lasttwo1024_20261120`; keep all other training settings
unchanged. Generate and check the submission:

```bash
docker compose run --rm dev bash -c 'python -m src.predict models/resnet18_lasttwo1024_20261120/resnet18_lasttwo_1024_fold?_seed42.pt --out submissions/resnet18_lasttwo1024_20261120_folds.csv'
docker compose run --rm dev python scripts/check_submission.py submissions/resnet18_lasttwo1024_20261120_folds.csv
```

**Step 6 (2026-11-24):** Last-three-stage fine-tuning, ImageNet IMAGENET1K_V1; same gray1024 inputs, normalization and pooling as step5. Stem/layer1 and all BatchNorm statistics frozen; layer2/layer3/layer4 LR2e-5, head LR2e-3, encoder microbatch2, batch32, seed42, 12epochs, last epoch kept. Fresh ImageNet initialization as in step5, not additional training on step5 checkpoints. OOF 0.135669 versus step5 0.139482; keep. Full outputs: models/resnet18_lastthree1024_20261124.

**Step 6 submission:** `submissions/resnet18_lastthree1024_20261124_folds.csv`,
averaging the four final fold models. Public RMSE was **0.14586** on 2026-11-24,
improving on the previous best of 0.15292. All four full runs, W&B uploads
and submission checks completed normally; all 1,628 submission rows passed.

Pooled OOF RMSE improved from 0.139482 to 0.135669, with gains on all four
folds. The kept chain is reference -> step 2 -> step 3 -> step 4 -> step 5 -> step 6.
The public score is recorded as a separate check; keep decisions use OOF RMSE.

Reproduce training with `configs/resnet18_lastthree1024.yaml` for folds 0,1,2,3
and `--out models/resnet18_lastthree1024_20261124`. Generate and check the CSV:

```bash
docker compose run --rm dev bash -c 'python -m src.predict models/resnet18_lastthree1024_20261124/resnet18_lastthree_1024_fold?_seed42.pt --out submissions/resnet18_lastthree1024_20261124_folds.csv'
docker compose run --rm dev python scripts/check_submission.py submissions/resnet18_lastthree1024_20261124_folds.csv
```


**Step 7 result (2026-11-26):** Full encoder fine-tuning, including stem and
layer1, completed all four folds for 12 epochs. BatchNorm
running statistics stayed fixed; grayscale 1024, seed 42, effective batch 32,
microbatch 2, head LR 2e-3 and encoder LR 2e-5 were retained. Training,
validation and prediction used explicit FP16 with gradient scaling during
training; all 48 epoch logs show zero skipped optimizer updates. The last
epoch was kept for every fold.

Pooled OOF RMSE was **0.137020** on 1,794 scoreable images, versus step 6's
0.135669. Fold 2 improved, while folds 0, 1 and 3 worsened. Do not keep this
change; the next experiment builds on step 6. Scores were independently recomputed from the downloaded validation CSVs, with fold assignments, labels and image coverage verified.

The four-model submission `submissions/resnet18_all1024_fp16_20261126_folds.csv` passed the submission checker on all 1,628 rows. No public leaderboard score is recorded for this experiment.
