# Selected experiment history

## Experimental workflow

The initial experiments were conducted sequentially, with each new configuration building on the results of earlier experiments. As training became more computationally expensive, I parallelized several research directions across my local PC, Kaggle notebooks, AWS and an RTX5000 server. Limited GPU availability, training duration and occasional execution interruptions made a strictly sequential workflow impractical within the project deadline.

The later experiments therefore form several related research branches rather than a single chronological sequence. Each investigation has its own comparison baseline and motivation. The table is organized thematically to make these relationships easier to follow, while retaining dates where available. Several runs were concurrent: table adjacency does not imply checkpoint inheritance or use of the preceding row's results. The table presents selected experiments and related analyses, rather than every attempted run.

The same `group_strict` validation protocol was retained throughout the standard four-fold experiments. Differences in execution environments, numerical precision and training implementations are identified where they limit the interpretation of a comparison.

The validated development chain is summarized separately at the end of this document.

**Kept?** The yes/no annotations were consolidated retrospectively after the parallel investigations finished. `yes (historical improvement)` or `yes (historical ensemble)` records a development decision retained at that time, even if later superseded. `yes (final ...)` identifies an actual final component, prediction policy or selected submission. `no` distinguishes rejected modifications, comparison controls, research-only investigations and successful but ultimately unselected candidates. `no (standalone; historical ensemble member)` evaluates the standalone replacement decision while explicitly recording its earlier ensemble contribution. Row 18 was an earlier candidate, not a component of the final solution. The `kept?` decision is separate from whether a comparison improved strict OOF. Public scores are recorded as supplementary observations and informed some historical submission choices; they are not used to qualify any improvement in the required chain. The dated descriptions preserve what was known at each historical decision.

**Course requirements (original wording).**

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

The instructor-approved grouping of related changes and the qualifying development chain are explained at the end; these clarifications do not replace the requirements above.

Supported final-solution commands and historical configuration/implementation distinctions are in [docs/REPRODUCING.md](docs/REPRODUCING.md). A configuration link can be a historical record rather than a file accepted by the current training runner.

| # | change | why I expected it to help | config | fold 0 | fold 1 | fold 2 | fold 3 | out-of-fold | kept? |
|---|---|---|---|---|---|---|---|---|---|
| 0 | reference (course-provided CV results) | Starting baseline | [reference.yaml](configs/reference.yaml) | 0.1691 | 0.1840 | 0.2299 | 0.1781 | 0.1940 | yes (reference) |
| 1 | learning rate 2e-3 -> 1e-3; other settings unchanged | Smaller updates could make optimization more stable and improve generalization | [lr1e-3.yaml](configs/lr1e-3.yaml) | 0.1791 | 0.1890 | 0.2340 | 0.1821 | 0.1993 | no |
| 2 | image_size 768 -> 1024; other settings unchanged | Preserve fine text and blur detail lost when resizing | [resolution1024.yaml](configs/resolution1024.yaml) | 0.1748 | 0.1699 | 0.2164 | 0.1744 | 0.1870 | yes (historical improvement) |
| 3 | frozen ImageNet ResNet-18 on step 2 inputs | Transfer pretrained visual features to the small dataset | [resnet18_frozen1024.yaml](configs/resnet18_frozen1024.yaml) | 0.1792 | 0.1790 | 0.1835 | 0.1792 | 0.1804 | yes (historical improvement) |
| 4 | fine-tune ResNet-18 final block on step3 inputs | Adapt high-level pretrained features to OCR usability | [resnet18_lastblock1024.yaml](configs/resnet18_lastblock1024.yaml) | 0.1439 | 0.1400 | 0.1547 | 0.1404 | 0.1454 | yes (historical improvement) |
| 5 | fine-tune ResNet-18 last two stages on step4 inputs | Adapt mid-level features as well as the final stage | [resnet18_lasttwo1024.yaml](configs/resnet18_lasttwo1024.yaml) | 0.1330 | 0.1368 | 0.1497 | 0.1354 | 0.1395 | yes (historical improvement) |
| 6 | fine-tune ResNet-18 last three stages on step5 inputs | Adapt earlier text/blur features while keeping stem and layer1 fixed | [resnet18_lastthree1024.yaml](configs/resnet18_lastthree1024.yaml) | 0.1226 | 0.1327 | 0.1466 | 0.1351 | 0.1357 | yes (historical improvement) |
| 7 | fine-tune the entire ResNet-18 encoder on step6 inputs; FP16 | Adapt stem and layer1 features as well as the later stages | [resnet18_all1024.yaml](configs/resnet18_all1024.yaml) | 0.1300 | 0.1368 | 0.1402 | 0.1388 | 0.1370 | no |
| 8 | EfficientNet-B0 with early blocks frozen; FP16 | Test whether a different pretrained backbone captures complementary text/blur features | [efficientnet_b0_tail1024.yaml](configs/efficientnet_b0_tail1024.yaml) | 0.1364 | 0.1444 | 0.1416 | 0.1264 | 0.1364 | no (standalone) |
| 9 | fixed 50/50 per-image average of step6 ResNet and step8 EfficientNet | Combine complementary errors without fitting blend weights | [config.yaml](configs/experiments/09_resnet_efficientnet_blend/config.yaml) | 0.1179 | 0.1311 | 0.1353 | 0.1217 | 0.1268 | yes (historical ensemble) |
| 10 | ConvNeXt-Tiny with early stages frozen; FP16 | Test a different pretrained backbone while retaining the input and training recipe | [convnext_tiny_tail1024.yaml](configs/convnext_tiny_tail1024.yaml) | 0.1315 | 0.1278 | 0.1323 | 0.1205 | 0.1277 | no (standalone; historical ensemble member) |
| 11 | equal-thirds ResNet / EfficientNet / ConvNeXt ensemble | Add complementary ConvNeXt predictions using fixed weights | [config.yaml](configs/experiments/11_three_backbone_blend/config.yaml) | 0.1170 | 0.1258 | 0.1288 | 0.1155 | 0.1218 | yes (historical ensemble) |
| 12 | ConvNeXt encoder LR 2e-5 -> 1e-5; head LR unchanged | Smaller pretrained-weight updates might reduce late overfitting | [convnext_tiny_tail1024_enc1e-5.yaml](configs/convnext_tiny_tail1024_enc1e-5.yaml) | 0.1326 | 0.1300 | 0.1405 | 0.1275 | 0.1329 | no |
| 13 | ConvNeXt cache/input resolution 1024 -> 1536 | Preserve finer text and blur detail from the original photos | [convnext_tiny_tail1536.yaml](configs/convnext_tiny_tail1536.yaml) | 0.1225 | 0.1262 | 0.1309 | 0.1212 | 0.1253 | no (training cost) |
| 14 | enable native ConvNeXt stochastic depth in trainable stages | Regularize the pretrained features without larger inputs or extra epochs | [config.yaml](configs/experiments/14_convnext_stochastic_depth/config.yaml) | 0.1313 | 0.1270 | 0.1313 | 0.1233 | 0.1281 | no |
| 15 | ConvNeXt whole-page 512 px view plus four 512 px tiles from each 1024 px image | Combine page context with local text features to address sparse-page failures | [config.yaml](configs/experiments/15_convnext_local_views/config.yaml) | 0.1400 | 0.1414 | 0.1362 | 0.1235 | 0.1342 | no |
| 16 | ResNet-50 ImageNet V2; freeze stem/layer1 and fine-tune layer2/3/4 | Test a stronger pretrained ResNet with the same whole-page input and fine-tuning strategy | [config.yaml](configs/experiments/16_resnet50_lastthree/config.yaml) | 0.1258 | 0.1418 | 0.1436 | 0.1324 | 0.1362 | no (standalone) |
| 17 | Add 10% Extra Trees on local stroke features to step 11 | Test whether local contrast, sharpness and stroke coverage help on sparse pages | [config.yaml](configs/experiments/17_stroke_feature_blend/config.yaml) | 0.1166 | 0.1251 | 0.1304 | 0.1165 | 0.1223 | no |
| 18 | ResNet-18 with page and text-region crops at 1024 px | Test whether page and text-region crops improve usability prediction, especially on sparse pages | [config.yaml](configs/experiments/18_resnet_page_crop/config.yaml) | 0.1367 | 0.1347 | 0.1395 | 0.1307 | 0.1353 | no (earlier candidate) |
| 19 | Frozen DINOv2 ViT-S/14; 2026-12-03 | Test whether self-supervised features capture document quality differently from CNNs; vs CNN standalone controls | [config.yaml](configs/experiments/19_frozen_dinov2/config.yaml) | 0.155744 | 0.144767 | 0.149457 | 0.139938 | 0.147072 | no (standalone; blend tested) |
| 20 | Equal-four frozen-DINO/CNN blend; 2026-12-03 | Complement the retained crop-ResNet/EfficientNet/ConvNeXt errors; vs the crop-ResNet/EfficientNet/ConvNeXt ensemble associated with row 18 | [config.yaml](configs/experiments/20_frozen_dino_cnn_blend/config.yaml) | 0.122255 | 0.123060 | 0.124283 | 0.109242 | 0.119101 | no (OOF improved; not selected) |
| 21 | Multilevel ConvNeXt pooling; 2026-12-03 | Preserve intermediate spatial descriptors for small text and sparse pages; vs row 10 ConvNeXt; fixed row 18 ensemble replacement | [config.yaml](configs/experiments/21_convnext_multilevel/config.yaml) | 0.126253 | 0.130452 | 0.134459 | 0.120373 | 0.127706 | no (marginal gain) |
| 22 | ConvNeXt with RGB input; 2026-12-03 | Retain color evidence; compare with the matched grayscale control in row 25 | [config.yaml](configs/experiments/22_convnext_rgb/config.yaml) | 0.138616 | 0.124607 | 0.136822 | 0.120941 | 0.130239 | no |
| 23 | Text-aware ConvNeXt pooling; 2026-12-03 | Emphasize text-like regions instead of uniform spatial pooling; vs row 10 ConvNeXt | [config.yaml](configs/experiments/23_convnext_text_pooling/config.yaml) | 0.130596 | 0.127910 | 0.133696 | 0.121738 | 0.128332 | no |
| 24 | ConvNeXt with native-resolution detail; 2026-12-03 | Supplement the whole-page representation with original-resolution local detail; vs row 10 ConvNeXt; matched row 18 ensemble | [config.yaml](configs/experiments/24_convnext_native_detail/config.yaml) | 0.131745 | 0.128493 | 0.132277 | 0.120176 | 0.127793 | no (negligible blend gain) |
| 25 | Matched ConvNeXt control (reproduction only); 2026-12-03 | Reproduce the partially fine-tuned ConvNeXt in row 10 as a matched control for revised optimizer settings | [config.yaml](configs/experiments/25_convnext_matched_control/config.yaml) | 0.131872 | 0.127983 | 0.132478 | 0.121436 | 0.128162 | no (comparison control) |
| 26 | ConvNeXt: revised learning rates and weight decay; 2026-12-04 | Allow the trainable pretrained stages to adapt at a useful rate; vs row 25 matched control | [config.yaml](configs/experiments/26_convnext_revised_recipe/config.yaml) | 0.124374 | 0.113599 | 0.124869 | 0.113712 | 0.119348 | yes (recipe retained) |
| 27 | MobileNetV3-Large at 1536 px; 2026-12-04 | Test whether MobileNetV3 at higher resolution provides complementary errors to ConvNeXt | [config.yaml](configs/experiments/27_mobilenet1536/config.yaml) | 0.111570 | 0.127017 | 0.135916 | 0.118475 | 0.124023 | yes (final ensemble member) |
| 28 | 60% row 26 /40% row 27 ensemble; 2026-12-04 | Average complementary ConvNeXt and MobileNet errors; vs row 26 | [config.yaml](configs/experiments/28_convnext_mobilenet_blend/config.yaml) | 0.113482 | 0.113710 | 0.123259 | 0.111573 | 0.115895 | yes (historical ensemble) |
| 29 | MobileNet training 12 ->24 epochs; 2026-12-04 | Check whether additional optimization improves the new MobileNet recipe; vs row 27 | [config.yaml](configs/experiments/29_mobilenet_24epochs/config.yaml) | 0.114153 | 0.131394 | 0.132940 | 0.121237 | 0.125234 | no |
| 30 | Partially fine-tuned ConvNeXt-Tiny at 1536 px; 2026-12-04 | Preserve finer document detail with the successful recipe; vs row 26 at 1024 px | [config.yaml](configs/experiments/30_convnext1536_partial/config.yaml) | 0.119283 | 0.123757 | 0.125037 | 0.111645 | 0.119523 | yes (final ensemble member) |
| 31 | 50% row 30 /30% row 26 /20% row 27 ensemble; 2026-12-04 | Add the 1536 px ConvNeXt to the 60/40 ensemble in row 28; vs row 28 ensemble | [config.yaml](configs/experiments/31_cnn_partial_three_model_blend/config.yaml) | 0.113232 | 0.116186 | 0.121235 | 0.109428 | 0.115020 | yes (historical ensemble) |
| 32 | Fully fine-tuned ConvNeXt-Tiny at 1024 px; 2026-12-05 | Adapt the stem and earliest stage using the improved recipe; vs row 26, with its early stages frozen | [config.yaml](configs/experiments/32_convnext1024_full/config.yaml) | 0.120401 | 0.118386 | 0.125440 | 0.108208 | 0.117894 | yes (final weights, with mirror TTA) |
| 33 | 50% row 30 /30% row 32 /20% row 27 ensemble; 2026-12-05 | Replace the partially fine-tuned 1024 px ConvNeXt with its fully fine-tuned model; vs row 31 ensemble | [config.yaml](configs/experiments/33_cnn_full_three_model_blend/config.yaml) | 0.112239 | 0.117433 | 0.121458 | 0.106684 | 0.114302 | yes (historical ensemble) |
| 34 | Fully fine-tuned ConvNeXt-Tiny at 1536 px; 2026-12-05 | Test full fine-tuning at the larger input resolution; vs row 32 | [config.yaml](configs/experiments/34_convnext1536_full/config.yaml) | 0.119622 | 0.126458 | 0.127479 | 0.114576 | 0.121714 | no |
| 35 | Fully fine-tuned ConvNeXt1024 with LR 0.0001; 2026-12-06 | Check smaller equal head/backbone steps with full fine-tuning; vs row 32 LR 0.0003 control | [config.yaml](configs/experiments/35_convnext1024_lr1e-4/config.yaml) | 0.124872 | 0.116444 | 0.120518 | 0.104225 | 0.115881 | no (earlier candidate; OOF improved) |
| 36 | ConvNeXt1024 original +horizontal-mirror TTA; 2026-12-05 | Average a safe image symmetry without retraining; vs row 32 | [config.yaml](configs/experiments/36_convnext1024_mirror_tta/config.yaml) | 0.119595 | 0.117687 | 0.126102 | 0.108016 | 0.117745 | yes (final TTA policy) |
| 37 | 50% row 30 /30% row 36 /20% row 27 ensemble; 2026-12-05 | Check whether the standalone TTA gain transfers to the CNN ensemble; vs row 33 non-TTA ensemble | [config.yaml](configs/experiments/37_cnn_mirror_blend/config.yaml) | 0.112014 | 0.117243 | 0.121844 | 0.106768 | 0.114366 | yes (final CNN component) |
| 38 | Pseudo-labeling round1: three-model teacher, seed 44; 2026-12-08 | Expose the encoder to more unlabeled pages using the three-model teacher recorded in its configuration | [config.yaml](configs/experiments/38_pseudo_label_round1/config.yaml) | 0.118224 | 0.113397 | 0.127750 | 0.108513 | 0.117350 | no (research only) |
| 39 | Pseudo-labeling round2: four-model teacher, seed 45; 2026-12-08 | Test a stronger teacher that includes the first-round student in row 38 | [config.yaml](configs/experiments/39_pseudo_label_round2/config.yaml) | 0.115111 | 0.110816 | 0.121914 | 0.109360 | 0.114641 | no (research only; OOF improved) |
| 40 | Pseudo-labeling round3: seven-model teacher, seed 48; 2026-12-08 | Test whether teacher iteration continues to help beyond row 39 | [config.yaml](configs/experiments/40_pseudo_label_round3/config.yaml) | 0.111509 | 0.113830 | 0.124401 | 0.107708 | 0.114717 | no (no further standalone gain) |
| 41 | Labelled-only ConvNeXt-Tiny: matched long recipe; 2026-12-08 | Establish the labelled-only Tiny control for the matched two-by-two design | [config.yaml](configs/experiments/41_tiny_labelled_only/config.yaml) | 0.128527 | 0.113256 | 0.118403 | 0.105897 | 0.115989 | no (research control) |
| 42 | Labelled-only ConvNeXt-Small: matched long recipe; 2026-12-08 | Compare the Small backbone with the Tiny control in row 41 | [config.yaml](configs/experiments/42_small_labelled_only/config.yaml) | 0.120757 | 0.114480 | 0.116255 | 0.109183 | 0.114749 | no (research branch) |
| 43 | ConvNeXt-Tiny with Tiny/Small teacher pseudo labels; 2026-12-08 | Add pseudo labels from the labelled-only Tiny/Small teacher; compare with row 41 | [config.yaml](configs/experiments/43_tiny_pseudo_labelled/config.yaml) | 0.119274 | 0.112178 | 0.116053 | 0.105161 | 0.112753 | no (research only; OOF improved) |
| 44 | ConvNeXt-Small with Tiny/Small teacher pseudo labels; 2026-12-08 | Add the same teacher pseudo labels to Small; compare with row 42 | [config.yaml](configs/experiments/44_small_pseudo_labelled/config.yaml) | 0.116081 | 0.112653 | 0.114957 | 0.106852 | 0.112301 | no (research only; OOF improved) |
| 45 | Equal-weight backbone/data 2x2 ensemble; 2026-12-08 | Combine backbone and labelled/pseudo-labelled data diversity; vs rows 41-44, equal weights declared before final results | [config.yaml](configs/experiments/45_matched_two_by_two_blend/config.yaml) | 0.118798 | 0.110807 | 0.113856 | 0.104322 | 0.111493 | no (OOF improved; research only) |
| 46 | SAM2-rectified ConvNeXt1024; 2026-12-09 | Check whether geometric normalization helps the existing CNN recipe; vs row 32 same-model fold 0 | [config.yaml](configs/experiments/46_rectified_convnext/config.yaml) | 0.125136 | — | — | — | pilot/subset 0.125136 (n=380) | no (partial-fold test) |
| 47 | Rectified ConvNeXt with stricter geometry checks; 2026-12-09 | Reject geometrically implausible transformations using fixed checks; vs original SAM2 v1 fold 0 control | [config.yaml](configs/experiments/47_rectified_convnext_strict_geometry/config.yaml) | 0.122053 | — | — | — | pilot/subset 0.122053 (n=380) | no (partial-fold test) |
| 48 | Rectified ConvNeXt with higher-resolution input; 2026-12-09 | Separate input-resolution effects from stricter geometry; vs original SAM2 v1 fold 0 control | [config.yaml](configs/experiments/48_rectified_convnext_higher_resolution/config.yaml) | 0.120175 | — | — | — | pilot/subset 0.120175 (n=380) | no (partial-fold test) |
| 49 | Rectified ConvNeXt excluding flagged transformations; 2026-12-09 | Test whether excluding unreliable rectifications helps on a matched retained subset; vs matched original and unfiltered-SAM2 retained subsets | [config.yaml](configs/experiments/49_rectified_convnext_filtered/config.yaml) | 0.115125 | — | 0.122862 | — | pilot/subset 0.119689 (n=871) | no (restricted-subset comparison) |
| 50 | SAM2-rectified fully fine-tuned DINOv2 ViT-B/14; 2026-12-09 | Combine normalized page geometry with a trainable self-supervised transformer; vs row 32, CNN ensemble and matched partial rectified CNN references | [config.yaml](configs/experiments/50_rectified_dinov2/config.yaml) | 0.122560 | 0.099578 | 0.091390 | 0.090505 | 0.099992 | yes (final DINO component) |
| 51 | Rectified DINO75/CNN25 blend; 2026-12-09 | Complement the rectified DINO predictions with the exact mirrored CNN ensemble; vs row 50 + row 37 CNN component | [config.yaml](configs/experiments/51_dino75_cnn25/config.yaml) | 0.115140 | 0.099835 | 0.090334 | 0.086981 | 0.096860 | yes (selected final blend) |
| 52 | Rectified DINO80/CNN20 blend; 2026-12-09 | Complement the rectified DINO predictions with the exact mirrored CNN ensemble; vs row 50 + row 37 CNN component | [config.yaml](configs/experiments/52_dino80_cnn20/config.yaml) | 0.116399 | 0.099542 | 0.090010 | 0.087262 | 0.097115 | no (not selected) |
| 53 | Rectified DINO90/CNN10 blend; 2026-12-09 | Complement the rectified DINO predictions with the exact mirrored CNN ensemble; vs row 50 + row 37 CNN component | [config.yaml](configs/experiments/53_dino90_cnn10/config.yaml) | 0.119264 | 0.099317 | 0.090167 | 0.088469 | 0.098188 | yes (selected final blend) |

**Step 1 result:** Reducing the learning rate did not improve validation: pooled RMSE was 0.1993 on 1,794 scoreable photographs, versus the supplied reference's 0.1940. All four folds scored worse than the reference. Do not keep this change; the next experiment should build on the reference learning rate of 2e-3.

Scores for step 1 were computed from the four saved `models/lr1e-3/*_val.csv` files, filtering to `eval_ok == 1` and pooling squared errors across all rows. Row 0 contains the course-provided reference results, not a local four-fold rerun. The reference learning rate remains 2e-3.

**Step 2 result (2026-11-18):** Increasing grayscale input resolution to 1024 px reduced pooled RMSE to 0.187023 on the same 1,794 scoreable images, versus the supplied reference's 0.1940 (about 3.6% lower). Keep this change; the validated chain is reference -> step 2. Row 1 remains rejected.

All four full runs used seed 42, batch size 32 and 12 epochs, keeping the last epoch. Only `data.image_size` changed; the four `group_strict` folds, model, training settings and 1024 px resize cache stayed the same. Full run outputs are in `models/resolution1024_20261118/` and logged to W&B under that group.

**Submission at 2026-11-18:** `submissions/resolution1024_20261118_folds.csv`, the per-image mean of the four fold models. Uploaded manually; public RMSE was **0.21037** on 2026-11-18. The OOF score evaluates individual held-out fold models, not a separate out-of-fold estimate of their test-time ensemble.

**Public leaderboard results (2026-11-18):** Step 1 (learning rate 1e-3) scored **0.22450**; step 2 (1024 px) scored **0.21037**. Keep/reject decisions above use out-of-fold RMSE, rather than the public leaderboard.

**Step 3 result (2026-11-19):** Frozen ImageNet ResNet-18 reduced OOF RMSE to **0.180420**, versus step 2's 0.187023 (about 3.5% lower). Keep this change; the validated chain is reference -> step 2 -> step 3. The main gain is on fold 2; the other three folds are slightly worse than step 2.

Keep the 1024 px grayscale input, safe augmentation, fixed folds, seed 42, batch size 32, optimizer and 12-epoch schedule. Replace SmallCNN with `ResNet18_Weights.IMAGENET1K_V1`, frozen encoder/BatchNorm, mean/max pooling and a trainable linear head. Gray is repeated into three channels internally and uses the weights' fixed ImageNet normalization. Encoder microbatch 2 limits GPU memory while the effective training batch remains 32. Last-epoch weights were used; no best-epoch selection.

All four checkpoints and validation CSVs were saved before the last W&B upload was interrupted (there was an internet issue during training). Scoring and submission generation were recovered from those artifacts without retraining. Each checkpoint reproduced sampled stored validation predictions; fold coverage, labels and source hashes were verified. Training logs show a late validation plateau, with final scores within 0.0003 of their best epochs.

**Step 3 submission:** `submissions/resnet18_frozen1024_20261119_folds.csv`,
averaging the four final fold models. All 1,628 rows passed the submission
checker. Public RMSE was **0.20570** on 2026-11-19; no final submission selected.
The OOF score evaluates held-out fold models, not a separate ensemble score.

**Selection status at 2026-11-19:** no final submission had been chosen at that time.

**Step 4 (2026-11-19):** Final-block fine-tuning, ImageNet IMAGENET1K_V1; same gray1024 inputs, normalization and pooling as step3. Earlier blocks and all BatchNorm statistics frozen; final block LR 2e-5, head LR 2e-3, encoder microbatch 2, batch 32, seed 42, 12 epochs, last epoch kept. Fresh ImageNet initialization as in step3, not additional training on step3 checkpoints. OOF 0.145403 versus step3 0.180420; keep. Full outputs: models/resnet18_lastblock1024_20261119.

**Step 4 submission:**
`submissions/resnet18_lastblock1024_20261119_folds.csv`, the per-image mean of the four final fold models. Public RMSE was **0.16477** on 2026-11-19 after manual upload.

Step 4 lowers pooled RMSE by about 19.4% versus step 3 and improves all four folds. The validated chain is reference -> step 2 -> step 3 -> step 4. Fold 0 shows some late overfitting, but the predetermined last epoch is kept for every fold; no best-epoch selection was used.

**Step 5 (2026-11-20):** Last-two-stage fine-tuning, ImageNet IMAGENET1K_V1; same gray1024 inputs, normalization and pooling as step4. Stem/layer1/layer2 and all BatchNorm statistics frozen; layer3/layer4 LR 2e-5, head LR 2e-3, encoder microbatch 2, batch 32, seed 42, 12 epochs, last epoch kept. Fresh ImageNet initialization as in step4, not additional training on step4 checkpoints. OOF 0.139482 versus step4 0.145403; keep. Full outputs: models/resnet18_lasttwo1024_20261120.

**Step 5 submission:** `submissions/resnet18_lasttwo1024_20261120_folds.csv`, averaging the four final fold models. Public RMSE was **0.15292** on 2026-11-20 after manual upload.

Step 5 improves all four folds and reduces pooled RMSE by about 4.1% versus step 4. The validated chain is reference -> step 2 -> step 3 -> step 4 -> step 5.

**Step 6 (2026-11-24):** Last-three-stage fine-tuning, ImageNet IMAGENET1K_V1; same gray1024 inputs, normalization and pooling as step5. Stem/layer1 and all BatchNorm statistics frozen; layer2/layer3/layer4 LR 2e-5, head LR 2e-3, encoder microbatch 2, batch 32, seed 42, 12 epochs, last epoch kept. Fresh ImageNet initialization as in step5, not additional training on step5 checkpoints. OOF 0.135669 versus step5 0.139482; keep. Full outputs: models/resnet18_lastthree1024_20261124.

**Step 6 submission:** `submissions/resnet18_lastthree1024_20261124_folds.csv`, averaging the four final fold models. Public RMSE was **0.14586** on 2026-11-24, improving on the previous best of 0.15292.

Pooled OOF RMSE improved from 0.139482 to 0.135669, with gains on all four folds. The kept chain is reference -> step 2 -> step 3 -> step 4 -> step 5 -> step 6. The public score is recorded as a separate check; keep decisions use OOF RMSE.

**Step 7 result (2026-11-26):** Full encoder fine-tuning, including stem and layer1, completed all four folds for 12 epochs. BatchNorm running statistics stayed fixed; grayscale 1024, seed 42, effective batch 32, microbatch 2, head LR 2e-3 and encoder LR 2e-5 were retained. Training, validation and prediction used explicit FP16 with gradient scaling during training; all 48 epoch logs show zero skipped optimizer updates. The last epoch was kept for every fold.

Pooled OOF RMSE was **0.137020** on 1,794 scoreable images, versus step 6's 0.135669. Fold 2 improved, while folds 0, 1 and 3 worsened. Do not keep this change; the next experiment builds on step 6. Scores were independently recomputed from the downloaded validation CSVs, with fold assignments, labels and image coverage verified.

The four-model submission `submissions/resnet18_all1024_fp16_20261126_folds.csv` passed the submission checker on all 1,628 rows. No public leaderboard score is recorded for this experiment.

**Step 8 result (2026-11-27):** ImageNet EfficientNet-B0, stem and first MBConv stage frozen, remaining features fine-tuned; BatchNorm statistics fixed and stochastic depth disabled. Same grayscale 1024, strict folds, seed 42, effective batch 32, microbatch 2, head LR 2e-3, encoder LR 2e-5, 12 epochs and last-epoch policy; explicit FP16 with gradient scaling. All four folds completed without skipped optimizer updates. Independently recomputed OOF RMSE was **0.136429**, versus step 6's 0.135669. Folds 2 and
3 improved, while folds 0 and 1 worsened. The 1,628-row four-model submission passed ID/order/range checks; no public score is recorded. Outputs and the exact source/config records are saved under `models/efficientnet_b0_tail1024_fp16_20261127/`.

**Step 9 result (2026-11-27):** Fixed 50/50 per-image ensemble of step 6 ResNet-18 and step 8 EfficientNet-B0. Averaging the corresponding held-out fold predictions reduced pooled OOF RMSE to **0.126785** on 1,794 scoreable images, improving all four folds versus step 6 (about 6.5% lower overall). Keep this ensemble; step 8 remains rejected as a standalone replacement. No blend-weight search was used. The submission averages the two existing four-fold prediction files, giving equal contributions from eight models; all 1,628 rows passed checks. The OOF score evaluates fold-paired ensembles, not a separate OOF estimate of the eight-model test ensemble. Public RMSE was **0.14064** on 2026-11-27, improving on the previous best of 0.14586. Submission: `submissions/resnet18_efficientnet_b0_50_50_20261127.csv`.

**Step 10 result (2026-11-27):** ImageNet ConvNeXt-Tiny with stem and first stage frozen, remaining stages and pretrained final LayerNorm fine-tuned; mean/max regression pooling and stochastic depth disabled. Same grayscale 1024, strict folds, seed 42, effective batch 32, microbatch 2, head LR 2e-3, encoder LR 2e-5, 12 epochs and last-epoch policy; explicit FP16 with gradient scaling. All four folds completed with zero skipped optimizer updates. Independently verified OOF RMSE was **0.127716**, improving on the best single ResNet model's 0.135669 on folds 1, 2 and 3, but still slightly above the step 9 ensemble's 0.126785. Retain step 9 as the selected ensemble; at that date, ConvNeXt was the best standalone candidate. Public RMSE was **0.15** (rounded), worse than the step 9 ensemble's 0.14064. Full outputs and the source/config records are saved under `models/convnext_tiny_tail1024_fp16_20261127/` and its run notes.

**Step 11 result (2026-11-27):** Fixed equal-thirds per-image average of
step 6 ResNet, step 8 EfficientNet and step 10 ConvNeXt. Corresponding
held-out fold predictions gave OOF RMSE **0.121766**, improving all four folds
versus step 9's 0.126785. This updates the ensemble policy; ensembling counts once toward the signature, not as a second separate method. The submission averages three four-fold CSVs (12 models equally), and all 1,628 rows passed checks. OOF evaluates the fold-matched three-model policy, not the full test ensemble. Public RMSE was **0.13958** on 2026-11-27, improving on step 9's 0.14064 by 0.00106 (about 0.75%). CSV: `submissions/resnet_efficientnet_convnext_equal_20261127.csv`.

**Step 12 result (2026-12-01):** Halved only ConvNeXt's encoder learning rate
from 2e-5 to 1e-5 (`encoder_lr_scale: 0.005`); head LR remained 2e-3.
All other model, input, fold, seed, FP16, batch and 12-epoch/last-checkpoint
settings matched step 10. All four folds completed with zero skipped updates.
Independently recomputed OOF RMSE worsened from **0.127716 to 0.132926**, with
all four folds worse. Replacing only the ConvNeXt component in the unchanged
equal-thirds ensemble also worsened OOF from **0.121766 to 0.122754**.
Do not keep this LR change; retain the original ConvNeXt and step 11 ensemble.
No public score is recorded for this candidate.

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
1024 px model and ensemble as the working baseline; preserve the 1536 px
artifacts as a completed result. At that stage, the default for subsequent training stayed at 1024 px unless a
larger resolution was explicitly chosen. No public score is recorded.

**Step 14 result (2026-12-01):** Enabled ConvNeXt's native stochastic depth
only in trainable stages (maximum probability 0.1); frozen stages and
validation/test inference remained deterministic. All other step 10 settings
were retained, including 1024 px input, encoder LR 2e-5, head LR 2e-3,
FP16 and 12 epochs with the last checkpoint. The executed notebook confirms
all four folds completed and zero optimizer updates were skipped.

Notebook-reported pooled OOF RMSE was **0.1281**, slightly worse than the
original ConvNeXt's 0.127716. Folds 0, 1 and 2 improved slightly, while fold 3
worsened. Do not adopt this regularizer; retain the original 1024 px model and
step 11 ensemble. Scores are transcribed at the four-decimal precision printed
in the notebook. The results ZIP, trained checkpoints and per-image prediction
files were not retained locally, so independent CSV rescoring and ensemble
replacement checks are unavailable. The notebook reports a successful
1,628-row submission check; no public score is recorded.

**Step 15 result (2026-12-02):** A shared ConvNeXt encoder processed one
512 px whole-page view and four fixed 512 px tiles from the existing 1024 px
letterbox. A single head combined the global descriptor and mean/max local
descriptors; the loss remained at photograph level. Other step 10 settings
were retained, including the fixed four folds, original learning rates,
FP16, 12 epochs and the last checkpoint. All four runs completed with zero
skipped optimizer updates.

Pooled OOF RMSE was **0.134197**, versus **0.127716** for the original
ConvNeXt; all four folds scored worse. Replacing only ConvNeXt in the fixed
equal-thirds ensemble also worsened OOF RMSE, from **0.121766 to 0.123824**.
Do not keep this representation; retain the original 1024 px model and step 11
ensemble. No public score is recorded.

**Step 16 result (2026-12-02):** ResNet-50 with ImageNet V2 weights completed
all four fixed folds and 12 epochs, retaining the last checkpoint. The whole
1024 px grayscale page, mean/max pooling, original learning rates and stage
freezing strategy were retained. FP16 with gradient accumulation followed the
recent execution setup; the earlier ResNet-18 run used automatic native BF16.
All 48 epoch records show zero skipped optimizer updates.

Notebook-reported pooled OOF RMSE was **0.1362**, slightly worse than
ResNet-18's **0.135669**. Folds 2 and 3 improved, while folds 0 and 1 worsened.
Keep the existing selection. Scores are transcribed at the four-decimal
precision printed in the executed notebook; raw prediction files were not
available locally at that review, so independent CSV rescoring and the fixed ensemble
replacement comparison remained pending at that review. The notebook reports a successful
1,628-row submission check and completed results export. No public score is
recorded.

**Step 17 result (2026-12-02):** Fit Extra Trees on image-only local stroke
features using the same four strict folds. Standalone OOF RMSE was **0.16435**.
The fixed blend of 90% step 11 and 10% Extra Trees scored **0.12233**, versus
**0.12177** for step 11. Sparse-page RMSE rose from **0.14670 to 0.14863**.
The CPU check took about four minutes including feature extraction. The blend did not improve the parent; it was not retained.

**Step 18 result (2026-12-02):** Trained and predicted with the crop or full-photo fallback at 1024 px. Used the original strict folds and 12 epochs, retaining the last checkpoint. The crop ResNet-18 scored **0.135322** pooled OOF versus **0.135669** for the original. Replacing only the ResNet component in step 11 lowered OOF RMSE from **0.121766 to 0.121158**. The replacement helped three folds and worsened fold 0. The comparison with the original also includes FP16 and microbatch execution differences. The equal-weight crop ensemble scored **0.13806** on the public leaderboard, improving on **0.13958** by **0.00152** (about 1.09%). This was the best public score at 2026-12-02.

## Later research: evidence conventions and identifiers

The dated historical conclusions above are preserved. Later results supersede their earlier model selections. Rows identify experiments and comparisons, not a claim that adjacent rows form one linear development path. Parent relationships are stated explicitly.

Unless explicitly labelled pilot or subset, the new table scores are complete four-fold `group_strict` results on 1,794 `eval_ok` photographs, with fold counts 380/326/526/562. Where per-image prediction records were available, IDs, original targets, eligibility flags, uniqueness and scored coverage were checked before independent rescoring. Where only notebook metrics or fold-level records survive, the corresponding descriptions identify that evidence and its precision. Pooled RMSE is the square root of the mean individual squared errors. It is not the unweighted mean of four fold RMSEs. Missing folds are shown as dashes. A pilot/subset number in the last metric column is not full OOF.

Each configuration link records the experiment settings or ensemble formula. Historical output paths in this log identify original artifacts, not files that necessarily ship with the repository. As agreed with the instructor, unused investigations may be documented without executable code. The reproduction guide distinguishes available implementations from archival settings; exact retraining of every historical run is not claimed. A pilot is a preliminary, limited-scope experiment. The supplementary diagnostics below include their method, comparison and evaluation scope, even when they are not separate table rows or runnable from the submitted repository.

## Alternative feature representations

The early error inspection showed difficult small-font tables, sparse pages and local degradation that a single whole-page descriptor might average away. This motivated both input changes and changes to feature extraction. Row 22 changes grayscale input to RGB. Row 21 adds intermediate ConvNeXt descriptors, row 23 changes text-aware aggregation, and row 24 adds a native-resolution detail descriptor. They answer different questions; a negative result for one pooling design does not establish that all local information is useless.

Frozen DINOv2 row 19 scored 0.147072 standalone, but its errors differed from those of the retained CNNs. Adding it at 25% to the historical row 18 crop-ResNet/EfficientNet/ConvNeXt ensemble lowered local OOF from 0.121158 to 0.119101. The public blend score 0.13957 was worse than 0.13806 for its CNN parent, so the blend was not retained at that stage despite its OOF improvement. This is a selection decision, not a reversal of the measured OOF improvement. Complementarity made self-supervised features worth revisiting, without establishing that this frozen model was a superior standalone regressor.

Row 21 changed ConvNeXt standalone OOF only from 0.127716 to 0.127706; its fixed CNN replacement scored 0.120948 versus 0.121158. Row 23 scored 0.128332, and its replacement 0.121363. RGB row 22 scored 0.130239 against the matched grayscale control 0.128162. Row 24 scored 0.127793 versus 0.127716; its fixed ensemble replacement changed 0.121158 to 0.121115. These modest or negative changes did not resolve the generalization problem. The original source and failed comparisons are retained in the evidence inventory rather than being described as discarded without a reason.

## Backbone training and optimization

The successful settings are recorded as actually run; original source and initialization provenance are preserved.

Row 26 compares against the original ConvNeXt control in row 25, not an alleged new improvement from reproducing a model on another machine. The combined recipe changed head LR 0.002 to 0.0003, trainable backbone LR 0.00002 to 0.0003, and weight decay 0.05 to 0.01. The backbone remained partially frozen with `train_from=2`. Matched OOF improved from 0.128162 to 0.119348. Because all three optimizer settings changed, the result supports the combined recipe and does not isolate a single hyperparameter's effect.

Row 27 used MobileNetV3-Large at 1536 px, ImageNet1K V2 initialization and `train_from=4`, retaining fixed BatchNorm statistics. Its 0.124023 standalone score was worse than row 26, but the 60% row 26/40% row 27 blend scored 0.115895 and public 0.12737. Doubling MobileNet training to 24 epochs in row 29 worsened OOF to 0.125234. Row 30 used the row 26 ConvNeXt recipe at 1536 px and scored 0.119523. Adding it to the earlier blend produced the exact 50% row 30/30% row 26/20% row 27 ensemble, OOF 0.115020 and public 0.12604. This formula is not interchangeable with later similarly named three-model ensembles.

Row 32 changed the 1024 px ConvNeXt to full-network fine-tuning, including its stem, and scored 0.117894 versus row 26's 0.119348. Replacing only the 1024 px component in the three-CNN ensemble lowered OOF to 0.114302. The encoder remained in evaluation mode to disable stochastic depth; its trainable parameters still received gradients. All these models used mean/max pooling, effective batch 32, 12 epochs, seed 42 and final-epoch checkpoints.

The full 1536 experiment completed all four trainings but failed during the subsequent report because a baseline column had been renamed. Its notebook fold logs give pooled RMSE 0.121714 on the standard counts. It was worse than row 32; this value is reconstructed from recorded fold RMSEs rather than independently rescored prediction files. The later equal-LR 0.0001 variant completed all folds at 0.115881. Hardware/software differences between the control and candidates remain a limitation of that LR comparison.

Replacing row 32 with the lower-LR model in the three-CNN blend improved local OOF 0.114302 to 0.112899, but public 0.12461 was essentially unchanged. Its equal-four alternative scored 0.12482 publicly. Those are ensemble submission scores, not standalone scores for the lower-LR ConvNeXt.

Original-plus-horizontal-mirror TTA slightly improved the original row 32 standalone 0.117894 to 0.117745, while its earlier three-CNN ensemble slightly worsened 0.114302 to 0.114366. The TTA policy averages sigmoid probabilities from the original and flipped, already-preprocessed image, not logits. The final ensemble later used this exact mirrored CNN component. Its original test views were missing because the first TTA comparison skipped test inference; the exact missing mirror views were subsequently generated from the same historical checkpoints and verified by original-view replay. No training was repeated for that step.

## Semi-supervised learning, generalization and teacher imitation

This research branch investigates why apparently better validation can fail to improve the public score. It is a completed investigation separate from the final deployed rectified-DINO/CNN ensemble model. The analysis below examines pseudo-labeling, generalization and teacher imitation.

### Document diversity and preliminary pseudo-labels

The document-diversity experiment (RTX5000 Plan54, 2026-12-06) used the fully fine-tuned 1024 px ConvNeXt recipe from row 32 and compared two fold 0 training selections with 733 photographs and 264 optimizer updates each: 25 pages scored 0.133785, while 50 pages with the same photograph count scored 0.126514. The full 50-page/1,461-photo control scored 0.120401 with 540 updates. The matched reduced-data comparison supports a benefit from page diversity under that selection and budget. It does not show that photograph count or optimizer opportunity is irrelevant, nor provide a four-fold improvement.

The preliminary pseudo-label experiment (RTX5000 Plan52, 2026-12-06) used the row 32 ConvNeXt recipe and added fold-specific teacher predictions for unlabeled test photographs. The teacher was the same-fold probability blend of 50% Plan36, 30% Plan38 and 20% Plan34 (rows 30, 32 and 27, without the later mirror policy). On fold 2, the control scored 0.125440 and the weight 0.2 pseudo-label variant 0.123015. The follow-up weighting experiment (RTX5000 Plan56, 2026-12-06) used the same teacher composition and completed fold 0 for weights 0.2/0.5/1.0 at 0.119853/0.117032/0.117854, compared with 0.120401 for the original model. The remaining pseudo-label work was stopped. These are exploratory partial-fold comparisons; the apparent preference for 0.5 is not a robust full-OOF optimum. These two RTX5000 configurations pair one pseudo-label batch with each labeled optimizer update, rather than increasing the optimizer-update count through a larger concatenated dataset. Their objectives also differ slightly in loss normalization. The later AWS concatenated-data experiments do increase the update count, so that comparison has an additional optimization-budget confound.

The initial AWS five-epoch screen used ConvNeXt-Tiny at 1024 px, LR 0.0001 and a single same-fold teacher with pseudo-label weight 0.5 (controls `c5_s42`, `c5_s43`; students `pl5_s42`, `pl5_s43`). It illustrates seed uncertainty. On folds 0/2, the seed 42 pseudo-label pilot improved its control 0.128392 to 0.126004. The second-seed confirmation failed: the seed 43 pseudo-label pilot scored 0.128023 versus matched control 0.126880. These partial screens were not promoted into the validated improvement chain.

### Teacher iteration and the matched two-by-two design

The three-teacher student (row 38), second-round student (row 39), and third-round student (row 40) scored 0.117350, 0.114641 and 0.114717 respectively. The second round helped; a larger seven-member teacher did not continue the standalone improvement. Teacher composition and student seed both changed between these runs, so they do not establish an isolated causal effect of teacher strength.

The later matched design used seed 42 throughout and crossed backbone {ConvNeXt-Tiny, ConvNeXt-Small} with training data {labelled only, plus pseudo-labelled test photographs}. Both students used the mean of the corresponding fold's labelled-only Tiny and Small teachers. Teacher models did not see that fold's validation labels, and outer-validation photographs were not added to these four runs' training pools.

- the labelled-only Tiny model (row 41): labelled-only Tiny, 0.115989.
- the labelled-only Small model (row 42): labelled-only Small, 0.114749.
- the pseudo-labelled Tiny model (row 43): Tiny with pseudo labels, 0.112753.
- the pseudo-labelled Small model (row 44): Small with pseudo labels, 0.112301.

The common long recipe used 1024 px, 12 epochs, LR 0.0001, weight decay 0.01, effective batch 32 and the same strict folds. In this cached-input runner, labeled and pseudo-labeled examples are concatenated before batching, so the student performs more optimizer updates per epoch than its supervised counterpart. The observed gains cannot be attributed exclusively to pseudo-label supervision. Tiny used physical microbatch 8 and Small 4. Channels-last, GPU-cached pixels/augmentation and compilation were also used. The four cells form a matched comparison; implementation differences limit direct comparison with earlier results. Source hashes were recorded, but not every historical runner revision was preserved, which limits exact retraining.

The predeclared equal four-member ensemble scored 0.111493 locally. Both its original submission and its checkpoint-replay submission scored 0.12519 publicly, worse than 0.12461 for the preceding CNN blend. OOF improvement therefore did not establish a public gain. This ensemble remains a positive strict-OOF research result, not a retained final submission.

### Exposure mismatch: what the predictions support

The pseudo-labelled students encountered the competition test photographs during training, with teacher outputs as targets. Their outer-validation photographs were unseen. Independent checks of all four folds found student-minus-teacher RMS differences of 0.014776 on seen pseudo-pool test photographs versus 0.027847 on unseen validation for Tiny, and 0.014989 versus 0.030573 for Small. These differences are consistent with stronger teacher imitation on previously seen inputs. They do not prove that imitation alone caused the public-score gap: test targets are unavailable, and capture/domain shifts and ordinary sampling variation remain possible contributors.

The distinction matters because a lower error against true held-out validation targets can coexist with test predictions that stay close to the teacher. Training loss against a pseudo target is not evidence that the underlying OCR usability target has become more accurate.

### Cross-half investigations are transductive diagnostics

The cross-half work split the unlabeled pool into two halves and trained paired Tiny or Small students, initially inspecting predictions from the model that did not see the particular photograph. However, the pool included outer-validation photographs as unlabeled inputs alongside the test photographs. Consequently these scores are transductive diagnostics, not conventional strict four-fold OOF, even when outer-validation labels remain hidden. They are excluded from the validated improvement chain and are not principal improvement rows.

For the paired Tiny students, comparing the same scored validation photographs gave RMSE 0.113410 when the predicting student had seen the photograph with a pseudo label and 0.111832 when it had not. Student-minus-teacher RMS differences were 0.015442 and 0.025614 respectively. This supports the teacher-imitation hypothesis but does not isolate a causal effect. Routed diagnostic scores were 0.111832 for Tiny and 0.112605 for Small. Averaging both half models gave 0.111850 and 0.111593; flip-TTA means gave 0.111576 and 0.111596. These averaging policies use fixed weights and the current photograph only at deployment. We do not introduce a policy that selects a prediction model using a test image ID, looks up other test photographs or performs cross-photo inference.

A second cross-half Tiny teacher round gave plain-half-mean 0.111465: a small improvement that failed the predeclared 0.5% extension threshold. Stronger ImageNet22k-to 1k initialization subsequently gave Tiny 0.111458, or 0.111448 with TTA, and later Small 0.110843, or 0.110691 with TTA. These figures remain transductive diagnostics. The Tiny-round2/Small/Tiny 22k TTA ensemble scored 0.110435 under that diagnostic and 0.12380 publicly. It combined cross-half training, teacher iteration, TTA, backbone diversity and changed initialization. The public gain is not evidence isolating cross-half training alone. A later 22k-Small replacement scored 0.110066 under the same diagnostic; no later public score for that replacement is established in the collected records.

## Document rectification and transformer fine-tuning

Geometry was revisited after earlier unsuccessful classical page-detection work because letterboxing retains perspective and background, whereas the OCR-derived target was generated on a rectified document. Increasing image size or changing CNN pooling had not resolved the error gap. The automatic SAM2 pipeline compared classical geometry, DocAligner corner models, PageScan/HQ-SAM, UVDoc and automatic SAM2 in a fixed 100-photo stress panel, rather than treating every preprocessing method as a new trained usability network.

SAM2 was selected after visual inspection. The recorded 100-photo review marked 95 good and 5 flagged cases of differing severity, including wrong-region selections, clipping and background effects. This stress-panel count is not a population-wide failure estimate. A full-corpus gallery was subsequently used for review and 61 labelled photographs were flagged for the separate row 49 exclusion comparison. Visual judgments are not exact boundary/text-coverage annotations, and the available flags do not prove perfect inspection coverage or semantic correctness of every automatically accepted transformation.

The original automatic SAM2 checks accepted 1,806/1,841 training and 1,610/1,628 test transformations. The remaining inputs used deterministic original-image letterboxing, including no-candidate/failed cases. Acceptance measures compliance with automatic geometry rules; an accepted mask can still select the wrong object. SAM2 is frozen, processes each photograph independently and uses no document ID, reference page, OCR or human per-ID override in the final policy. Mask ranking, corner ordering, original-pixel bilinear warp, 2% margin and fallbacks are retained exactly in the source snapshot.

Row 46's original rectified-CNN fold 0 scored 0.125136 versus 0.120401 for the original-image row 32. The same v1 control was later completed on fold 2 under the geometry/resolution comparison at 0.121156; together those controls score 0.122841 on 906 matched photographs. This is explicitly a reused partial control, not four-fold row 46 OOF. The geometry/resolution comparison's stricter-geometry and higher-resolution arms completed fold 0 only, scoring 0.122053 and 0.120175. The stricter arm's fold 2 was stopped and the higher-resolution fold 2 was not run. No combined geometry-plus-resolution result is inferred.

Row 49 removed the flagged photographs and compared exactly the same retained validation IDs. Its 871 scoreable fold 0/2 photographs gave 0.119689, versus 0.120184 for the restricted original-image control and 0.114455 for the restricted unfiltered-SAM2 reference. The filtered variant was not kept. Removing training photographs also reduced the update count, and this result cannot be compared directly with full 1,794-image OOF.

These limited CNN comparisons did not establish that rectification was useless. Row 50 made an approved grouped transition: original automatic SAM2 geometry, a fully fine-tuned DINOv2 ViT-B/14, a rectangular page tensor, a continuous-target BCE objective and a layer-wise optimizer recipe. It retained all training photographs in the eligible training pool and the original folds (the training loader still drops incomplete batches as configured). There was no manual removal of failed transformations in the final row 50 inputs.

The actual grayscale tensor is `[N, 1, 1092, 770]`. The rectified or fallback image is 1024 pixels wide and 1448 high; area resizing produces a 770-by-1089 page, then padding adds one pixel above and two below. Grayscale is repeated into RGB with ImageNet normalization. Standard non-register ViT-B/14 spatial patch tokens are mean/max pooled; CLS is excluded. All transformer blocks, embeddings and final normalization are trainable. AdamW uses head LR 0.001, final-block LR 0.0001, layer-wise decay 0.75, and weight decay 0.05 except biases/LayerNorm. Training uses 12 epochs, seed 42, native BF16 and effective/microbatch 32. The evaluated checkpoint is epoch 12. This is not a rectification-only ablation.

Row 50 scored 0.099992 OOF and 0.10742 publicly. Fold 0 worsened slightly against row 32 while folds 1/2/3 improved substantially. On the 97 eligible matched photographs from a previously selected set of 100 difficult cases, pooled RMSE decreased from 0.318120 for row 32 to 0.256130 for row 50; mean prediction-minus-target bias remained +0.144815. This is a subset-level improvement, not a claim that every individual photograph improved. Tables remained the weakest family at 0.121517. Tables with font size at most 8pt scored 0.144153 across 270 photographs and accounted for 15 of the 30 largest absolute errors. Very low-usability photographs also remained overestimated. These findings support a substantial representation/model improvement without claiming that geometry or the changed objective alone caused it.

## Final prediction policy and selected submissions

The CNN component uses the 1536 px partially fine-tuned ConvNeXt (row 30), the 1024 px fully fine-tuned ConvNeXt with horizontal-mirror TTA (row 36), and MobileNetV3-Large at 1536 px (row 27):

`CNN = 0.50 * ConvNeXt1536 + 0.30 * ConvNeXt1024_TTA + 0.20 * MobileNet1536`.

Each named model contributes its four-fold mean probability prediction. Only the 1024 px ConvNeXt averages original and mirrored views. This CNN component scores 0.114366 OOF. It uses the LR 0.0003 weights behind row 32, not the later LR 0.0001 variant. EfficientNet and pseudo-labelled students are not members of this final CNN component.

The final blends combine that CNN with the rectified DINOv2 in row 50. The 75/25, 80/20 and 90/10 weights were explored on the available OOF data; their evaluation is not an independent weight-selection test.

- Row 51: `0.75 * RectifiedDINO + 0.25 * CNN`; OOF 0.096860, public 0.10745.
- Row 52: `0.80 * RectifiedDINO + 0.20 * CNN`; OOF 0.097115, public 0.10719.
- Row 53: `0.90 * RectifiedDINO + 0.10 * CNN`; OOF 0.098188, public 0.10705.

The selected final submissions are DINO90/CNN10 and DINO75/CNN25. The lowest-OOF option is not the best-public option; the two selected blends reflect these complementary selection criteria. Both improve on the rectified DINO standalone, while their relative ranking differs between local OOF and the public leaderboard. Public scores identify submitted predictions and are not substituted for validation scores.

Both selected submissions use the same 16 final regressor checkpoints: four per model, plus frozen SAM2 preprocessing weights and the exact image-only preprocessing and model construction. Complete raw-image replay and its numerical limits are summarized below; the reproduction guide records the original and replayed CSV hashes.

## Full inference verification

On 2026-12-11, a fresh Git-bundle checkout of commit `08364a37920a3fe70cecd54e219dfcadc5ef4dfe` built both Docker environments, verified all 17 original weight files by SHA-256, and generated both complete 1,628-image submissions offline from raw photographs and fresh caches. Original prediction CSVs were used only afterwards for verification.

DINO75/CNN25 differed on 35 rows: maximum absolute difference 1.1102230246251565e-16 and RMS difference 1.2305464939284878e-17. DINO90/CNN10 differed on 13 rows: the same maximum absolute difference and RMS difference 7.752198751854236e-18. Every differing value was one float64 ULP apart. Strict zero-tolerance comparisons failed and the CSV hashes were not identical; numerical reproduction succeeded to floating-point precision. The precise historical operation responsible for the last-bit differences was not established, and the implementation/checkpoints were not altered to force a match.

This verification reproduced inference from the original checkpoints. Separate training smoke tests preceded it; full training from scratch was not repeated. [The reproduction guide](docs/REPRODUCING.md#full-inference-reproduction) preserves original/replayed hashes and the detailed comparison. Row 53 remains the final table entry, with DINO90/CNN10 OOF RMSE 0.098188.

## Validated development chain

The model-development lineage is reference (row 0, 0.1940) → higher resolution (row 2, 0.1870) → frozen pretrained ResNet (row 3, 0.1804) → progressive fine-tuning (rows 4/5/6, 0.1454/0.1395/0.1357) → ConvNeXt standalone branch (row 10, 0.1277) → improved training recipe (row 26, 0.119348, matched control row 25=0.128162) → full ConvNeXt fine-tuning (row 32, 0.117894) → rectified DINO transition (row 50, 0.099992) → final ensemble (row 51=0.096860 or row 53=0.098188).

Rows 2/3/4/5 alone supply four validated non-ensemble improvements within the early fixed-fold chain; row 6 supplies a further one. Row 10 was originally not retained as a replacement for the then-better CNN ensemble: its subsequent role is the parent of the standalone ConvNeXt research branch. Row 25 is a matched reproduction control, not an additional improvement. The instructor permits historical models to be replaced later and related changes to be grouped, including the row 50 transition.

This lineage does not imply perfectly isolated ablations at every arrow. In particular, row 26 changes several optimizer settings and row 50 changes geometry, representation, backbone and training recipe together. Cross-half diagnostics, partial folds, restricted subsets, ordinary seed repetitions and the three final blend ratios are not counted as separate validated changes. The final ensemble counts as one prediction-policy idea.
