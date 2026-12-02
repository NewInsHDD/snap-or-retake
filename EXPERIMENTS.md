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
| 8 | EfficientNet-B0 with early blocks frozen; FP16 | Test whether a different pretrained backbone captures complementary text/blur features | `configs/efficientnet_b0_tail1024.yaml` | 0.1364 | 0.1444 | 0.1416 | 0.1264 | 0.1364 | no |
| 9 | fixed 50/50 per-image average of step6 ResNet and step8 EfficientNet | Combine complementary errors without fitting blend weights | `scripts/blend_submissions.py` | 0.1179 | 0.1311 | 0.1353 | 0.1217 | 0.1268 | yes |
| 10 | ConvNeXt-Tiny with early stages frozen; FP16 | Test a different pretrained backbone while retaining the input and training recipe | `configs/convnext_tiny_tail1024.yaml` | 0.1315 | 0.1278 | 0.1323 | 0.1205 | 0.1277 | no (ensemble retained) |
| 11 | equal-thirds ResNet / EfficientNet / ConvNeXt ensemble | Add complementary ConvNeXt predictions using fixed weights | `scripts/blend_submissions.py` | 0.1170 | 0.1258 | 0.1288 | 0.1155 | 0.1218 | yes (OOF) |
| 12 | ConvNeXt encoder LR 2e-5 -> 1e-5; head LR unchanged | Smaller pretrained-weight updates might reduce late overfitting | `configs/convnext_tiny_tail1024_enc1e-5.yaml` | 0.1326 | 0.1300 | 0.1405 | 0.1275 | 0.1329 | no |
| 13 | ConvNeXt cache/input resolution 1024 -> 1536 | Preserve finer text and blur detail from the original photos | `configs/convnext_tiny_tail1536.yaml` | 0.1225 | 0.1262 | 0.1309 | 0.1212 | 0.1253 | no (training cost) |
| 14 | enable native ConvNeXt stochastic depth in trainable stages | Regularize the pretrained features without larger inputs or extra epochs | `convnext_tiny_tail1024_sd.yaml` (notebook source) | 0.1313 | 0.1270 | 0.1313 | 0.1233 | 0.1281 | no |
| 15 | ConvNeXt whole-page 512px view plus four 512px tiles from each 1024px image | Combine page context with local text features to address sparse-page failures | `convnext_tiny_localviews1024.yaml` (notebook source) | 0.1400 | 0.1414 | 0.1362 | 0.1235 | 0.1342 | no |
| 16 | ResNet-50 ImageNet V2; freeze stem/layer1 and fine-tune layer2/3/4 | Test a stronger pretrained ResNet with the same whole-page input and fine-tuning strategy | `resnet50_lastthree1024.yaml` (notebook source) | 0.1258 | 0.1418 | 0.1436 | 0.1324 | 0.1362 | no (standalone) |
| 17 | Add 10% Extra Trees on local stroke features to step 11 | Test whether local contrast, sharpness and stroke coverage help on sparse pages | fixed CPU diagnostic | 0.1166 | 0.1251 | 0.1304 | 0.1165 | 0.1223 | no |

**Step 1 result:** Reducing the learning rate did not improve validation: pooled RMSE was 0.1993 on 1,794 scoreable photographs, versus the supplied reference's 0.1940. All four folds scored worse than the reference. Do not keep this change; the next experiment should build on the reference learning rate of 2e-3.

Scores for step 1 were computed from the four saved `models/lr1e-3/*_val.csv` files, filtering to `eval_ok == 1` and pooling squared errors across all rows. Row 0 contains the course-provided reference results, not a local four-fold rerun. The reference learning rate remains 2e-3.

**Step 2 result (2026-11-18):** Increasing grayscale input resolution to 1024 px reduced pooled RMSE to 0.187023 on the same 1,794 scoreable images, versus the supplied reference's 0.1940 (about 3.6% lower). Keep this change; the validated chain is reference -> step 2. Row 1 remains rejected.

All four full runs used seed 42, batch size 32 and 12 epochs, keeping the last epoch. Only `data.image_size` changed; the four `group_strict` folds, model, training settings and 1024 px resize cache stayed the same. Full run outputs are in `models/resolution1024_20261118/` and logged to W&B under that group.

Reproduce the full experiment:

```bash
docker compose run --rm dev python scripts/sanity.py --config configs/resolution1024.yaml
docker compose run --rm dev bash -c 'for k in 0 1 2 3; do python -m src.train --fold $k --config configs/resolution1024.yaml --out models/resolution1024_20261118 || exit; done'
docker compose run --rm dev python scripts/oof.py models/resolution1024_20261118
docker compose run --rm dev bash -c 'python -m src.predict models/resolution1024_20261118/smallcnn_1024_fold?_seed42.pt --out submissions/resolution1024_20261118_folds.csv'
docker compose run --rm dev python scripts/check_submission.py submissions/resolution1024_20261118_folds.csv
```

**Current submission:** `submissions/resolution1024_20261118_folds.csv`, the per-image mean of the four fold models. Uploaded manually; public RMSE was **0.21037** on 2026-11-18. The OOF score evaluates individual held-out fold models, not a separate out-of-fold estimate of their test-time ensemble.

**Public leaderboard results (2026-11-18):** Step 1 (learning rate 1e-3) scored **0.22450**; step 2 (1024 px) scored **0.21037**. Keep/reject decisions above use out-of-fold RMSE, rather than the public leaderboard.

**Step 3 result (2026-11-19):** Frozen ImageNet ResNet-18 reduced OOF RMSE to **0.180420**, versus step 2's 0.187023 (about 3.5% lower). Keep this change; the validated chain is reference -> step 2 -> step 3. The main gain is on fold 2; the other three folds are slightly worse than step 2.

Keep the 1024 px grayscale input, safe augmentation, fixed folds, seed 42, batch size 32, optimizer and 12-epoch schedule. Replace SmallCNN with `ResNet18_Weights.IMAGENET1K_V1`, frozen encoder/BatchNorm, mean/max pooling and a trainable linear head. Gray is repeated into three channels internally and uses the weights' fixed ImageNet normalization. Encoder microbatch 2 limits GPU memory while the effective training batch remains 32. Last-epoch weights were used; no best-epoch selection.

All four checkpoints and validation CSVs were saved before the last W&B upload was interrupted (there was an internet issue during training). Scoring and submission generation were recovered from those artifacts without retraining. Each checkpoint reproduced sampled stored validation predictions; fold coverage, labels and source hashes were verified. Training logs show a late validation plateau, with final scores within 0.0003 of their best epochs.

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
`submissions/resnet18_lastblock1024_20261119_folds.csv`, the per-image mean of the four final fold models. All 1,628 rows passed the submission checker and an independent check of IDs/order, uniqueness and finite values in [0,1]. The full run and W&B uploads completed normally. Public RMSE was **0.16477** on 2026-11-19 after manual upload.

Step 4 lowers pooled RMSE by about 19.4% versus step 3 and improves all four folds. The validated chain is reference -> step 2 -> step 3 -> step 4. Fold 0 shows some late overfitting, but the predetermined last epoch is kept for every fold; no best-epoch selection was used.

Reproduce step 4 training with `configs/resnet18_lastblock1024.yaml` and
`--out models/resnet18_lastblock1024_20261119` for folds 0,1,2,3. Generate the CSV:

```bash
docker compose run --rm dev bash -c 'python -m src.predict models/resnet18_lastblock1024_20261119/resnet18_lastblock_1024_fold?_seed42.pt --out submissions/resnet18_lastblock1024_20261119_folds.csv'
docker compose run --rm dev python scripts/check_submission.py submissions/resnet18_lastblock1024_20261119_folds.csv
```

**Step 5 (2026-11-20):** Last-two-stage fine-tuning, ImageNet IMAGENET1K_V1; same gray1024 inputs, normalization and pooling as step4. Stem/layer1/layer2 and all BatchNorm statistics frozen; layer3/layer4 LR2e-5, head LR2e-3, encoder microbatch2, batch32, seed42, 12epochs, last epoch kept. Fresh ImageNet initialization as in step4, not additional training on step4 checkpoints. OOF 0.139482 versus step4 0.145403; keep. Full outputs: models/resnet18_lasttwo1024_20261120.

**Step 5 submission:** `submissions/resnet18_lasttwo1024_20261120_folds.csv`, averaging the four final fold models. All 1,628 rows passed the submission checker and independent ID/order/range/hash checks. All full runs and W&B uploads completed normally. Public RMSE was **0.15292** on 2026-11-20 after manual upload.

Step 5 improves all four folds and reduces pooled RMSE by about 4.1% versus step 4. The validated chain is reference -> step 2 -> step 3 -> step 4 -> step 5. Reproduce training with `configs/resnet18_lasttwo1024.yaml` for folds 0,1,2,3 and `--out models/resnet18_lasttwo1024_20261120`; keep all other training settings unchanged. Generate and check the submission:

```bash
docker compose run --rm dev bash -c 'python -m src.predict models/resnet18_lasttwo1024_20261120/resnet18_lasttwo_1024_fold?_seed42.pt --out submissions/resnet18_lasttwo1024_20261120_folds.csv'
docker compose run --rm dev python scripts/check_submission.py submissions/resnet18_lasttwo1024_20261120_folds.csv
```

**Step 6 (2026-11-24):** Last-three-stage fine-tuning, ImageNet IMAGENET1K_V1; same gray1024 inputs, normalization and pooling as step5. Stem/layer1 and all BatchNorm statistics frozen; layer2/layer3/layer4 LR2e-5, head LR2e-3, encoder microbatch2, batch32, seed42, 12epochs, last epoch kept. Fresh ImageNet initialization as in step5, not additional training on step5 checkpoints. OOF 0.135669 versus step5 0.139482; keep. Full outputs: models/resnet18_lastthree1024_20261124.

**Step 6 submission:** `submissions/resnet18_lastthree1024_20261124_folds.csv`, averaging the four final fold models. Public RMSE was **0.14586** on 2026-11-24, improving on the previous best of 0.15292. All four full runs, W&B uploads and submission checks completed normally; all 1,628 submission rows passed.

Pooled OOF RMSE improved from 0.139482 to 0.135669, with gains on all four folds. The kept chain is reference -> step 2 -> step 3 -> step 4 -> step 5 -> step 6. The public score is recorded as a separate check; keep decisions use OOF RMSE.

Reproduce training with `configs/resnet18_lastthree1024.yaml` for folds 0,1,2,3 and `--out models/resnet18_lastthree1024_20261124`. Generate and check the CSV:

```bash
docker compose run --rm dev bash -c 'python -m src.predict models/resnet18_lastthree1024_20261124/resnet18_lastthree_1024_fold?_seed42.pt --out submissions/resnet18_lastthree1024_20261124_folds.csv'
docker compose run --rm dev python scripts/check_submission.py submissions/resnet18_lastthree1024_20261124_folds.csv
```


**Step 7 result (2026-11-26):** Full encoder fine-tuning, including stem and layer1, completed all four folds for 12 epochs. BatchNorm running statistics stayed fixed; grayscale 1024, seed 42, effective batch 32, microbatch 2, head LR 2e-3 and encoder LR 2e-5 were retained. Training, validation and prediction used explicit FP16 with gradient scaling during training; all 48 epoch logs show zero skipped optimizer updates. The last epoch was kept for every fold.

Pooled OOF RMSE was **0.137020** on 1,794 scoreable images, versus step 6's 0.135669. Fold 2 improved, while folds 0, 1 and 3 worsened. Do not keep this change; the next experiment builds on step 6. Scores were independently recomputed from the downloaded validation CSVs, with fold assignments, labels and image coverage verified.

The four-model submission `submissions/resnet18_all1024_fp16_20261126_folds.csv` passed the submission checker on all 1,628 rows. No public leaderboard score is recorded for this experiment.


**Step 8 result (2026-11-27):** ImageNet EfficientNet-B0, stem and first MBConv stage frozen, remaining features fine-tuned; BatchNorm statistics fixed and stochastic depth disabled. Same grayscale 1024, strict folds, seed 42, effective batch 32, microbatch 2, head LR 2e-3, encoder LR 2e-5, 12 epochs and last-epoch policy; explicit FP16 with gradient scaling. All four folds completed without skipped optimizer updates. Independently recomputed OOF RMSE was **0.136429**, versus step 6's 0.135669. Folds 2 and
3 improved, while folds 0 and 1 worsened. The 1,628-row four-model submission passed ID/order/range checks; no public score is recorded. Outputs and the exact source/config archive are saved under `models/efficientnet_b0_tail1024_fp16_20261127/`.


**Step 9 result (2026-11-27):** Fixed 50/50 per-image ensemble of step 6 ResNet-18 and step 8 EfficientNet-B0. Averaging the corresponding held-out fold predictions reduced pooled OOF RMSE to **0.126785** on 1,794 scoreable images, improving all four folds versus step 6 (about 6.5% lower overall). Keep this ensemble; step 8 remains rejected as a standalone replacement. No blend-weight search was used. The submission averages the two existing four-fold prediction files, giving equal contributions from eight models; all 1,628 rows passed checks. The OOF score evaluates fold-paired ensembles, not a separate OOF estimate of the eight-model test ensemble. Public RMSE was **0.14064** on 2026-11-27, improving on the previous best of 0.14586. Submission: `submissions/resnet18_efficientnet_b0_50_50_20261127.csv`.


**Step 10 result (2026-11-27):** ImageNet ConvNeXt-Tiny with stem and first stage frozen, remaining stages and pretrained final LayerNorm fine-tuned; mean/max regression pooling and stochastic depth disabled. Same grayscale 1024, strict folds, seed 42, effective batch 32, microbatch 2, head LR 2e-3, encoder LR 2e-5, 12 epochs and last-epoch policy; explicit FP16 with gradient scaling. All four folds completed with zero skipped optimizer updates. Independently verified OOF RMSE was **0.127716**, improving on the best single ResNet model's 0.135669 on folds 1, 2 and 3, but still slightly above the step 9 ensemble's 0.126785. Retain step 9 as the selected ensemble; ConvNeXt is the best standalone candidate so far. All 1,628 submission rows passed ID/order/range checks. Public RMSE was **0.15** (rounded), worse than the step 9 ensemble's 0.14064. Full outputs and the source/config archive are saved under `models/convnext_tiny_tail1024_fp16_20261127/` and its run notes.


**Step 11 result (2026-11-27):** Fixed equal-thirds per-image average of
step 6 ResNet, step 8 EfficientNet and step 10 ConvNeXt. Corresponding
held-out fold predictions gave OOF RMSE **0.121766**, improving all four folds
versus step 9's 0.126785. This updates the ensemble policy; ensembling counts once toward the signature, not as a second separate method. The submission averages three four-fold CSVs (12 models equally), and all 1,628 rows passed checks. OOF evaluates the fold-matched three-model policy, not the full test ensemble. Public RMSE was **0.13958** on 2026-11-27, improving on step 9's 0.14064 by 0.00106 (about 0.75%). This is the best public result so far. CSV: `submissions/resnet_efficientnet_convnext_equal_20261127.csv`.

**Reproduce steps 8-11:** The two configs and model implementations are
included in the repository. Prepare the shared 1024 px cache once, then train
each architecture on the original four folds (12 epochs, last checkpoint):

```bash
docker compose run --rm dev python -m src.prepare --config configs/efficientnet_b0_tail1024.yaml

docker compose run --rm dev bash -c 'for k in 0 1 2 3; do python -m src.train --fold "$k" --config configs/efficientnet_b0_tail1024.yaml --out models/efficientnet_b0_tail1024_fp16_20261127 || exit; done'
docker compose run --rm dev python scripts/oof.py models/efficientnet_b0_tail1024_fp16_20261127

docker compose run --rm dev bash -c 'for k in 0 1 2 3; do python -m src.train --fold "$k" --config configs/convnext_tiny_tail1024.yaml --out models/convnext_tiny_tail1024_fp16_20261127 || exit; done'
docker compose run --rm dev python scripts/oof.py models/convnext_tiny_tail1024_fp16_20261127
```

Generate the two four-fold prediction files from those checkpoints. The
ResNet prediction file is reproduced using the step 6 commands above.

```bash
docker compose run --rm dev bash -c 'python -m src.predict models/efficientnet_b0_tail1024_fp16_20261127/efficientnet_b0_tail_1024_fold?_seed42.pt --batch-size 2 --workers 2 --out submissions/efficientnet_b0_tail1024_fp16_20261127_folds.csv'
docker compose run --rm dev python scripts/check_submission.py submissions/efficientnet_b0_tail1024_fp16_20261127_folds.csv

docker compose run --rm dev bash -c 'python -m src.predict models/convnext_tiny_tail1024_fp16_20261127/convnext_tiny_tail_1024_fold?_seed42.pt --batch-size 2 --workers 2 --out submissions/convnext_tiny_tail1024_fp16_20261127_folds.csv'
docker compose run --rm dev python scripts/check_submission.py submissions/convnext_tiny_tail1024_fp16_20261127_folds.csv
```

Create and check the fixed 50/50 and equal-thirds ensembles. These commands
create new files and leave the input predictions intact; the output filenames
must not already exist. No blend weights are fitted.

```bash
docker compose run --rm dev python scripts/blend_submissions.py submissions/resnet18_lastthree1024_20261124_folds.csv submissions/efficientnet_b0_tail1024_fp16_20261127_folds.csv --out submissions/resnet18_efficientnet_b0_50_50_20261127.csv
docker compose run --rm dev python scripts/check_submission.py submissions/resnet18_efficientnet_b0_50_50_20261127.csv

docker compose run --rm dev python scripts/blend_submissions.py submissions/resnet18_lastthree1024_20261124_folds.csv submissions/efficientnet_b0_tail1024_fp16_20261127_folds.csv submissions/convnext_tiny_tail1024_fp16_20261127_folds.csv --out submissions/resnet_efficientnet_convnext_equal_20261127.csv
docker compose run --rm dev python scripts/check_submission.py submissions/resnet_efficientnet_convnext_equal_20261127.csv
```


**Step 12 result (2026-12-01):** Halved only ConvNeXt's encoder learning rate
from 2e-5 to 1e-5 (`encoder_lr_scale: 0.005`); head LR remained 2e-3.
All other model, input, fold, seed, FP16, batch and 12-epoch/last-checkpoint
settings matched step 10. All four folds completed with zero skipped updates.
Independently recomputed OOF RMSE worsened from **0.127716 to 0.132926**, with
all four folds worse. Replacing only the ConvNeXt component in the unchanged
equal-thirds ensemble also worsened OOF from **0.121766 to 0.122754**.
Do not keep this LR change; retain the original ConvNeXt and step 11 ensemble.
All 1,628 standalone submission rows passed ID/order/range checks; no public
score is recorded for this candidate.

Reproduce with the step 10 commands using
`configs/convnext_tiny_tail1024_enc1e-5.yaml` and output folder
`models/convnext_tiny_tail1024_enc1e-5_fp16_20261201`. The model type and
checkpoint filename pattern stay `convnext_tiny_tail_1024_fold?_seed42.pt`.


**Step 13 result (2026-12-01):** Increased only the ConvNeXt input/cache
resolution from 1024 to 1536, rebuilding the cache from raw images and using
the original encoder LR 2e-5. All other step 10 settings remained unchanged;
all four folds completed 12 epochs with zero skipped updates. Verified OOF
RMSE improved from **0.127716 to 0.125273** (about 1.9%). Folds 0, 1 and 2
improved, while fold 3 worsened. Replacing only ConvNeXt in the fixed
equal-thirds ensemble improved OOF from **0.121766 to 0.121155** (about 0.5%).

Summed training-loop time across all four folds increased from 5,315 to
11,232 seconds (**2.11x**); these figures exclude preparation, validation,
prediction and concurrent scheduling. The small ensemble gain does not
justify the additional training cost for later experiments. Retain the
1024px model and ensemble as the working baseline; preserve the 1536px
artifacts as a completed result. Future training stays at 1024px unless a
larger resolution is explicitly chosen. No public score is recorded.

Reproduce this historical test with the step 10 commands using
`configs/convnext_tiny_tail1536.yaml`, output folder
`models/convnext_tiny_tail1536_fp16_20261201`, and checkpoint pattern
`convnext_tiny_tail_1536_fold?_seed42.pt`. Run preparation with this config to
build the separate 1536px cache; do not upsample the old 1024px cache.


**Step 14 result (2026-12-01):** Enabled ConvNeXt's native stochastic depth
only in trainable stages (maximum probability 0.1); frozen stages and
validation/test inference remained deterministic. All other step 10 settings
were retained, including 1024px input, encoder LR 2e-5, head LR 2e-3,
FP16 and 12 epochs with the last checkpoint. The executed notebook confirms
all four folds completed and zero optimizer updates were skipped.

Notebook-reported pooled OOF RMSE was **0.1281**, slightly worse than the
original ConvNeXt's 0.127716. Folds 0, 1 and 2 improved slightly, while fold 3
worsened. Do not adopt this regularizer; retain the original 1024px model and
step 11 ensemble. Scores are transcribed at the four-decimal precision printed
in the notebook. The results ZIP, trained checkpoints and per-image prediction
files were not retained locally, so independent CSV rescoring and ensemble
replacement checks are unavailable. The notebook reports a successful
1,628-row submission check; no public score is recorded.


**Step 15 result (2026-12-02):** A shared ConvNeXt encoder processed one
512px whole-page view and four fixed 512px tiles from the existing 1024px
letterbox. A single head combined the global descriptor and mean/max local
descriptors; the loss remained at photograph level. Other step 10 settings
were retained, including the fixed four folds, original learning rates,
FP16, 12 epochs and the last checkpoint. All four runs completed with zero
skipped optimizer updates.

Pooled OOF RMSE was **0.134197**, versus **0.127716** for the original
ConvNeXt; all four folds scored worse. Replacing only ConvNeXt in the fixed
equal-thirds ensemble also worsened OOF RMSE, from **0.121766 to 0.123824**.
Do not keep this representation; retain the original 1024px model and step 11
ensemble. No public score is recorded.


**Step 16 result (2026-12-02):** ResNet-50 with ImageNet V2 weights completed
all four fixed folds and 12 epochs, retaining the last checkpoint. The whole
1024px grayscale page, mean/max pooling, original learning rates and stage
freezing strategy were retained. FP16 with gradient accumulation followed the
recent execution setup; the earlier ResNet-18 run used automatic native BF16.
All 48 epoch records show zero skipped optimizer updates.

Notebook-reported pooled OOF RMSE was **0.1362**, slightly worse than
ResNet-18's **0.135669**. Folds 2 and 3 improved, while folds 0 and 1 worsened.
Keep the existing selection. Scores are transcribed at the four-decimal
precision printed in the executed notebook; raw prediction files are not yet
available locally, so independent CSV rescoring and the fixed ensemble
replacement comparison remain pending. The notebook reports a successful
1,628-row submission check and completed results export. No public score is
recorded.

**Step 17 result (2026-12-02):** Fit Extra Trees on image-only local stroke
features using the same four strict folds. Standalone OOF RMSE was **0.16435**.
The fixed blend of 90% step 11 and 10% Extra Trees scored **0.12233**, versus
**0.12177** for step 11. Sparse-page RMSE rose from **0.14670 to 0.14863**.
The CPU check took about four minutes including feature extraction.
