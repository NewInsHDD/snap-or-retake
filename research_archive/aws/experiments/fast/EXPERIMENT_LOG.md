# Fast pilot log (folds 0+2, 5 epochs, last-epoch policy, seed 42 unless noted)

Control c5_s42: ConvNeXt-Tiny full fine-tune, 1024, LR 1e-4, 5 epochs -> pooled 0.128392 (f0 .119851, f2 .134225).
Goal: >=1% relative pooled reduction (<= 0.1271) that survives a seed check.

## readpool5_s42 -> 0.130304 (f0 .112017, f2 .142057): REJECT standalone (+1.5%)
Hypothesis: text-mass-weighted local readability pooling matches how CER averages over characters.
Change: head only. Stop: clearly worse than control on both folds.
Result: fold0 -6.5%, fold2 +5.8%. Helped tables (.1416->.1297), small text <=8pt (.1273->.1196), <.4 bins,
baseline-hard 51 (.3452->.3261); hurt prose/sparse and .6-.8 bin. Fold2 trains only on tables/receipts/twocol
and holds out prose/sparse, so the learned "where is text" weights transfer poorly to unseen families.
Possible ensemble complement (errors differ by family); not a standalone win.

## c5_s43 -> 0.126880 (f0 .114651, f2 .135026)
Seed noise floor: pooled differs 1.2% from seed 42 (fold0 alone 4.4%). Control mean of 2 seeds = 0.12764.
Decision rule from here: a candidate must beat the 2-seed control mean by >=1% and be confirmed with a 2nd seed.

## r1536_s42 -> 0.132981 (f0 .121967, f2 .140401): REJECT (+3.6% vs s42, +4.2% vs 2-seed mean)
Worse on both folds than both control seeds; train RMSE also higher at epoch 5 (.080 vs .075), so at 5 epochs
the 1536 input is under-fitted rather than better; 2.4x GPU cost. Not pursued at this budget.
(original plan below)
Hypothesis: 1536 long edge keeps small-text stroke detail lost at 1024. Old recipe gained ~1.9% OOF
going 1024->1536 (step 10 .1277 -> step 13 .1253); full fine-tune LR1e-4 at 1536 never completed.
Change: cache/input size 1024 -> 1536 (same resize function, same everything else).
Expect: >=1% pooled gain, mainly small-text and <0.2 bins. Cost ~2.3x GPU time.
Stop: fold0 val after epoch 3 worse than control by >0.01.

## pl5_s42 -> 0.126004 (f0 .117713, f2 .131670): CANDIDATE (-1.86% vs s42, -1.28% vs 2-seed mean .12764)
Better than seed-42 control on both folds; fold2 beats both seeds (.1317 vs .1342/.1350), fold0 is between seeds.
Gain mainly prose (.1136/.1120 -> .1081) and hard-51 set (.3452 -> .3256); sparse/receipt/table neutral.
EMA side reading .126060: no gain over last-epoch weights (cosine-to-zero already settles them). EMA dropped as idea.
Next: seed check pl5_s43 (student seed 43, teacher c5_s43), compared with c5_s43 (.126880).
(original plan below)
Hypothesis: test photos are 1628 photos of *different pages*. Exp54 showed page diversity is the main
lever (25->50 pages: -5.4% RMSE). Fold-safe pseudo-labels (teacher = c5_s42 fold-k model, which never saw
fold-k labels) expose the encoder to unseen pages/layouts. Historical Exp56 (12 ep, weight .5) fold0 .1204 -> .1170.
Change: add all test photos with teacher predictions, per-sample loss weight 0.5. Everything else = c5_s42.
Cost ~2.1x per epoch. Expect >=1% pooled. Stop: worse than control on both folds.

## Infrastructure (16:40): EMA side evaluation added to fast.py
Every run from pl5 on also keeps a per-step EMA (decay 0.98, ~1.2 epoch horizon) of the weights and writes
fold*/val_private_ema.csv. Training itself is unchanged (no RNG use), so it is a free second reading.
Why: epoch-to-epoch val RMSE swings ~0.003-0.005 at fold level; 2-seed ensemble c5_s42+c5_s43 = 0.12535
(-1.8% vs the 2-seed mean), so averaging weights may capture part of that variance at zero cost.

## dp1_s42 -> see results.csv: REJECT standalone (pooled ~= control mean)
fold0 .1242 (worse than both seeds .1199/.1147), fold2 .1308 (better than both seeds .1342/.1350). Train RMSE
.083 vs .075 at epoch 5: the regularizer slows fitting within a 5-epoch budget; net pooled effect within seed noise.
(original plan below)
Hypothesis: train RMSE .07 vs val .12-.13 is a page-generalization gap; parent runs encoder in eval(),
so stochastic depth (torchvision default 0.1 for ConvNeXt-T) was off. Re-enabling it regularizes at zero cost.
Stop: worse than both control seeds on both folds.

## pl5_s43 -> 0.128023 (f0 .113699, f2 .137445): seed check FAILS (+0.9% vs matched control c5_s43 .126880)
2-seed means: pseudo .12702 vs control .12764 = -0.5%, inside the 1.2% seed noise. pl5 not accepted.
fold2 swung .1317 -> .1374 between seeds; single runs cannot resolve <~1.5% effects here.

## llrd75_s42 -> 0.130980 (f0 .121829, f2 .137212): REJECT (+2.6% vs s42, worse on both folds)
Train RMSE .083 vs .075 at epoch 5. Pattern with dp1 and r1536: anything that slows fitting hurts at 5 epochs,
while 12 epochs (AWS control fold0 .1254) also hurts -> current LR/epochs near the optimum; noise dominates.

## Ensemble analysis (no GPU): every pair of the 7 completed runs, averaged, beats the mean of its members by
-0.6% .. -2.6% (21 pairs; only c5_s42+pl5_s42, whose teacher is c5_s42, is below -0.9%). Seed variance is the
dominant error term, so averaging two independently-trained 5-epoch models is the reliable lever.
c5_s42+c5_s43 = 0.125353 (-1.8% vs 2-seed mean, -2.4% vs s42). Cost 2x5 epochs < one 12-epoch run, which was worse.
(original llrd plan below)
Hypothesis: uniform LR 1e-4 rewrites low-level ImageNet filters on only ~1380 photos; stage-wise decay 0.75
(stem x0.32 ... head x1) keeps generic edge/stroke features. Stop: same rule.

## c5_s44 -> 0.135600 (f0 .115021, f2 .148705): noise floor is larger than thought
3 control seeds: .128392 / .126880 / .135600, mean .130290, sd .00466 (3.6% of mean). fold2 alone .134-.149.
Revised rule: compare 3-seed means; a single-seed result is only a screening signal.
Pairwise 2-seed control ensembles: .12535/.13004/.12867, mean .12802 (-1.7% vs mean single); 3-seed ens .12726 (-2.3%).

## lr2_s42 -> 0.126274 (f0 .121362, f2 .129707): SCREEN PASS (-1.6% vs s42, -3.1% vs 3-seed control mean)
Hypothesis from dp1/llrd/r1536: slower fitting hurts at 5 epochs, so faster fitting (LR 1e-4 -> 2e-4) may help.
Train RMSE .061 vs .068 at epoch 5 (fits faster, as intended). fold2 .1297 is the best fold2 of all runs.
Seed checks lr2_s43, lr2_s44 queued (3 vs 3 seeds).

## lr2 seed checks -> ACCEPTED: LR 2e-4 beats LR 1e-4 on all 3 matched seeds
| seed | LR 1e-4 | LR 2e-4 | change |
| 42 | .128392 | .126274 | -1.6% |
| 43 | .126880 | .121445 | -4.3% |
| 44 | .135600 | .131031 | -3.4% |
3-seed mean single .126250 vs .130290 = -3.1%. 3-seed ensemble .12233 vs .12726 = -3.9%.
Bias also smaller (lr2 s42 -.003, s44 -.020 vs control -.015/-.021). New control = lr2 (LR 2e-4).
Infrastructure: analyze.py (CPU: ensembles, per-family/bin/size breakdown, worst images);
fast.py --arch <torchvision name> (TVNet in models.py: convnext_small, efficientnet_v2_s weights cached).

## Failure analysis (lr2_s43, best single): where the error is
Folds are grouped (group_strict/page/layout/photographer disjoint) and family-confounded: fold0 = receipt+table,
fold2 = prose+sparse. So each fold tests transfer to *unseen document families*.
- Family bias: sparse -.048 (40% of SSE, rmse .149), table +.047 (30% of SSE), prose -.025, receipt ok (.077).
- Usability bins: regression to the mean: >.8 under-predicted (-.063 bias, 36% of SSE), .2-.6 over-predicted (+.07).
- size 10-12pt bias -.06 (mostly sparse pages). Worst images: 7.5pt tables predicted ~.75 but true ~.3;
  12pt sparse pages true ~1.0 predicted ~.55.
Interpretation: much of the error is family-level calibration shift that no seed/LR change can fix on held-out
families; but blending different backbones can reduce variance part. Next: lr3 (trend), then other backbones.

## Post-hoc linear recalibration (CPU): REJECT
Fit y = c0 + c1*pred on one fold, apply to the other: slope ~1.0 (.95-1.01), so no global shrinkage to fix;
only the intercept moves, and fold biases have opposite sign (+.026 / -.036) -> cross-fold RMSE worse by 5-10%.
The "regression to the mean" by usability bin is conditional-on-y noise, not a calibrable slope.

## effv2s_lr5_s42: crashed (non-finite loss in FP16, epoch 1). Added --precision; retry with bf16.
## Incident 19:28-20:05: queue9 was started twice and the cancelled lr3_s43 survived, so 3 trainings shared the GPU
(two writing cnxs_lr2_s42). That explains the 5.4x slow epochs. All three killed, their run dirs deleted; no
completed result was affected (lr3_s42 and earlier ran alone). Relaunched once as queue10.sh.

## 2026-12-07 23:55 New runner fast2.py (engineering only) + move to full 4-fold OOF
Goal from student: beat the handoff by >=1%. Handoff references (strict 4-fold OOF, 1794 rows):
best standalone 0.115881 (ConvNeXt1024 LR1e-4 12 ep) -> target <= 0.11472; equal-4 ensemble 0.113443 -> <= 0.11231.
fast2.py: letterboxed uint8 pixels cached once (cache/letterbox_u8, pixel-identical to src.data.letterbox: max diff 0.0
on 20 photos), GPU-resident training set + GPU flip/shift, micro-batch 8, loss accumulated on GPU, batch-16 inference,
torch.compile, per-fold test_pred.csv. Replay check: lr2_s43 fold0 checkpoint through the new predict path gives
0.1136281 vs stored 0.1136277 (max |dpred| 2e-4, fp16). Measured: the L4 is memory-bandwidth bound on ConvNeXt@1024:
32-image step 1.60 s (mb2) / 1.77 s (mb8) eager, 1.36 s compiled mb8. So the listed CPU/sync fixes free the CPU
(no workers) but the real speedup is ~13% from compile; the GPU itself is the limit.
Selection rule declared now: candidates are judged on pooled 4-fold OOF; final ensemble = equal mean of
predeclared members (no weight fitting on OOF).

### c2_s42 (fast2 control): ConvNeXt-T 1024, LR 2e-4, 5 ep, all 4 folds. Establishes the 4-fold level of the fast recipe.
### e8_s42: same, 8 epochs. Hypothesis: fold2 (unseen prose/sparse) improved with 12 ep in the handoff (.1205 vs .127-.141
at 5 ep), so a longer cosine at LR 2e-4 should help fold2 without the fold0 loss seen at 12 ep LR1e-4. Stop: pooled worse than c2_s42.

## c2_s42 -> 0.117504 4-fold (f0 .118787 f1 .115776 f2 .125321 f3 .109814), 24 GPU-min. Handoff standalone 0.115881.
## e8_s42 -> 0.118972 (f0 .125791 f1 .121008 f2 .126825 f3 .104574): REJECT standalone. Longer training helps fold3 only,
hurts fold0/1 (train RMSE .040 -> overfit to seen pages). Kept as ensemble member: c2_s42+e8_s42 = 0.11659.
Seed/epoch ensembles of one recipe give small gains; the handoff ensemble gained from diverse members (1536, MobileNet, EffNet).

### pl3t_s44 (queued): fold-safe pseudo-labels on all 1628 test photos, weight .5, teacher = mean of the fold-k models
of c2_s42+c2_s43+e8_s42 (none saw fold-k labels). Change vs pl5: 3-model teacher instead of a single 5-ep model
(teacher noise was the suspected reason pl5 failed its seed check) and evaluated on all 4 folds.
Expect: pooled below the c2 seed mean; mainly fold2 (unseen families). Stop: not better than c2 seed mean.
### r15_s42 (queued): 1536 input, LR 2e-4, micro-batch 4, 5 ep. r1536 at LR1e-4 under-fitted (train .080 vs .075);
LR 2e-4 fits faster. Main purpose: resolution-diverse ensemble member (handoff partial ConvNeXt1536 helped sparse/receipt).
## c2_s43 -> 0.122696 (f0 .116742 f1 .118956 f2 .141712 f3 .108796). fold2 seed spread .125-.142 (sparse bias -.050).
Ensembles: c2_s42+c2_s43 .11803, +e8_s42 .11697.
### cnxs_s42 (queued): ConvNeXt-Small (torchvision IMAGENET1K_V1), same recipe, 4 folds; architecture-diverse member.
## pl3t_s44 -> 0.117350 (f0 .118224 f1 .113397 f2 .127750 f3 .108513): ACCEPT as candidate. vs c2 2-seed mean .12010 = -2.3%;
vs c2_s42 -0.1%. hard set (fixed by c2_s42) .3226 -> .3050. Ensembles: c2_s42+pl3t .11574; c2_s42+c2_s43+e8+pl3t .11625.
### pl4t_s45 / pl4tw1_s46 (queued): pseudo-label round 2, teacher = mean of fold-k models of c2_s42+c2_s43+e8_s42+pl3t_s44
(all fold-safe; pl3t's own fold-k teacher never saw fold-k labels). Weight .5 and 1.0. Expect each <= pl3t; stop if both worse.
## r15_s42 -> 0.128673 (f0 .116065 f1 .125330 f2 .147079 f3 .119941): REJECT, also as member (5-member ens worse with it).
1536 at 5 ep stays under-fitted / unstable on unseen families, 2.4x cost. Not pursued.
### h12_s42 (queued first): handoff best recipe (LR 1e-4, 12 ep) on this machine with fast2. It was better than c2 on
fold2/fold3 and worse on fold0, so it is a recipe-diverse member and the matched-machine control the goal asked for.
(pl4tw1_s46 dropped from the queue for now.)
## cnxs_s42 -> 0.118480 (f0 .120070 f1 .121997 f2 .117684 f3 .116043): standalone ~c2, but best fold2 so far and the most
diverse member: c2_s42+cnxs .11544, pl3t+cnxs .11530, c2_s42+pl3t+cnxs .11472.
Final-ensemble rule declared now (to avoid picking subsets on OOF): equal mean of ALL completed 4-fold fast2 runs except
configurations rejected as a whole (r15 1536). Currently c2_s42,c2_s43,e8_s42,pl3t_s44,cnxs_s42 = 0.11533.
### cnxspl_s47, cnxs_s43 (queued): ConvNeXt-Small with fold-safe pseudo-labels (5-model teacher), and a second Small seed.
## h12_s42 -> 0.115989 (f0 .128527 f1 .113256 f2 .118403 f3 .105897): reproduces the handoff best standalone (0.115881)
on this machine with fast2 (+0.09%), so fast2 is a faithful pipeline. Best standalone of ours; fold0 worst, fold2/3 best.
All-member equal ensemble (rule above, 6 runs) = 0.11457: -1.13% vs handoff standalone 0.115881.
Still above the handoff equal-4 ensemble 0.113443 (needs <= 0.11231 for -1%).
### cnxs12_s42 (queued, replaces cnxs_s43): ConvNeXt-Small with the long recipe; h12 shows the long recipe gives the best
standalone members and cnxs is the most diverse architecture. Then cnxspl_s47.
## pl4t_s45 -> 0.114641 (f0 .115111 f1 .110816 f2 .121914 f3 .109360): ACCEPT. Single model -1.07% vs handoff standalone
0.115881 and -2.3% vs pl3t_s44 (round 1). Iterating fold-safe pseudo-labels with a stronger teacher keeps helping.
All-member equal ensemble (7 runs) 0.11412. Nested (leave-one-fold-out) weight fitting is WORSE than equal mean
(6 members: .11726 vs .11457) because fold-family shifts make fitted weights not transfer -> keep equal weights.
### Queue reordered: cnxs12_s42 (running) -> pl7t_s48 (round 3, teacher = all 7 members) -> cnxspl7_s47 (Small, same teacher).
## cnxs12_s42 -> 0.114749 (f0 .120757 f1 .114480 f2 .116255 f3 .109183): ConvNeXt-Small long recipe, best fold2 (.1163).
-0.98% vs handoff standalone. All-member equal ensemble (8 runs) = 0.11339, now just below handoff equal-4 0.113443.
(For information only, not the selection rule: h12+pl4t+cnxs12 = 0.11205.)
## pl7t_s48 -> 0.114717 (f0 .111509 f1 .113830 f2 .124401 f3 .107708): round 3 = round 2 (plateau). All-9 equal 0.11315.
### queued: h12pl9_s49 (tiny long recipe + pseudo, 9-member teacher), cnxs12pl9_s50 (Small long recipe + pseudo).
Hypothesis: pseudo-labels gave -2.3%/-4.6% on the 5-ep recipe; the long-recipe members are the strongest, so combining
should give the strongest members. Stop: if h12pl9 is not better than h12_s42, skip the (3.5 h) Small variant.
## cnxspl7_s47 -> 0.115760 (f0 .116321 f1 .112095 f2 .128668 f3 .104135): pseudo-labels help Small too (-2.3% vs cnxs_s42),
but fold2 got worse (.1177 -> .1287). All-10 equal 0.11311 (-0.29% vs handoff ensemble): members are now highly correlated.

## 2026-12-08 11:00 Student guidance: final = averaged ensemble, <=5 models, genuine ideas, no seed/hyperparameter fishing.
Final ensemble declared BEFORE the last two runs finish (no subset search on OOF): one member per idea, equal mean:
 2 backbones (ConvNeXt-Tiny, ConvNeXt-Small) x {plain, fold-safe pseudo-labelled test photos}, long recipe (LR 1e-4, 12 ep),
 plus the 5-ep pseudo-label round-2 Tiny (pl4t_s45, best standalone so far):
   h12_s42, cnxs12_s42, h12pl9_s49, cnxs12pl9_s50, pl4t_s45.
Seeds differ only because each run was given a new seed by default; no seed was selected for its score.
No more seed repeats, no new LR/epoch sweeps.
## 2026-12-08 11:02 Revised (student: no multi-seed ensembles; defendable ideas only):
Final = equal mean of a 2x2 design, one model per cell, all long recipe (LR 1e-4, 12 ep, ConvNeXt default recipe):
   backbone {Tiny, Small} x training data {labelled only, + fold-safe pseudo-labelled test photos}
   = h12_s42, cnxs12_s42, h12pl9_s49, cnxs12pl9_s50.   (pl4t_s45 dropped: same idea as h12pl9, other recipe.)
Earlier "all-member" seed ensembles are withdrawn as final candidates (kept in the log as history).
## 2026-12-08 11:06 Teacher cleaned up (defendability). The 9-member teacher of h12pl9/cnxs12pl9 contains seed repeats and
chained pseudo rounds; hard to defend. cnxs12pl9_s50 cancelled before it started; h12pl9_s49 finishes as evidence only.
Final pipeline (declared before results; all seed 42, the project default; pseudo weight .5 = the historical Exp56 value):
 1) labelled-only Tiny h12_s42 and Small cnxs12_s42 (long recipe);
 2) teacher for fold k = mean of their fold-k models on the 1628 unlabelled test photos (never saw fold-k labels);
 3) h12plTS_s42 and cnxs12plTS_s42 = same recipes + pseudo-labelled test photos;
 4) final = equal mean of the 4 models (and per-member test prediction = mean of its 4 fold models).
## 11:21 h12pl9_s49 stopped (fold1, incomplete; 9-member teacher not defendable). GPU handed to queue19.
h12pl9_s49 partial evidence (not used in final): fold0 .1147 vs h12 .1285, fold1 .1108 vs .1133.
## 11:25 Tesseract training-data idea (teacher approved: OCR only to create TRAINING labels, never on test/inference).
Feasibility plan: separate conda env 'ocr' (pytorch env untouched). Step 1 = calibration: run our Tesseract pipeline on
real fold-training photos and compare our CER with the official cer (Spearman). Only if agreement is high do we generate
labels for synthetic training images. Reference text per page = OCR of that page's highest-usability training photo
(usability >= .99 means official OCR matched the page text to <= 1% CER).
## 11:45 Tesseract label calibration -> STOP the OCR-label branch (negative, documented).
150 random scored training photos of 47 pages with a >=.97 reference photo; our pipeline = Tesseract 5 (conda-forge, eng/hun)
on the unrectified photo. Agreement with the official usability: Spearman .175 (CER-based), .297 (order-free word recall);
RMSE .62, mean .25 vs official .77. The official labels come from fiducial-based rectification to A4 200 DPI, and the
fiducials are painted over in the released photos (and auto-rectification failed in the handoff, 5/178), so labels we
would generate for new training images would be far noisier than our models' own predictions. Not worth GPU time.
Env kept at snap-or-retake/envs/ocr (separate; pytorch env untouched). Script: ocr_calib.py. No OCR on test photos.
## h12plTS_s42 -> 0.112753 (f0 .119274 f1 .112178 f2 .116053 f3 .105161): pseudo-labels on long-recipe Tiny -2.8% vs h12_s42 (.115989); better on all 4 folds. Best standalone; -2.7% vs handoff standalone, -0.6% vs handoff 4-model ensemble.
## cnxs12plTS_s42 -> 0.112301 (f0 .116081 f1 .112653 f2 .114957 f3 ~.107): pseudo-labels on long-recipe Small -2.1% vs cnxs12_s42.
## FINAL (predeclared 11:06, equal mean, no weight fitting): h12_s42 + cnxs12_s42 + h12plTS_s42 + cnxs12plTS_s42
pooled 4-fold OOF (1794 eval_ok rows) = 0.111493 (f0 .118798 f1 .110807 f2 .113856 f3 .104322).
vs handoff 4-model ensemble 0.113443: -1.72%. vs handoff best standalone 0.115881: -3.79%.
Nested leave-one-fold-out weights: 0.111769 (no better than equal -> equal weights kept).
Not predeclared, information only: the two pseudo-labelled models alone (Tiny+Small) = 0.111230 (-1.95%).
Submission file (local only, NOT submitted): submissions/final_2x2_tiny_small_pseudo.csv (1628 rows; test pred of each
member = mean of its 4 fold models). Aggregate metrics: submissions/final_2x2_tiny_small_pseudo.json.
## 2026-12-08 Pre-submission audit (reproducibility + no seed selection)
Reproduction from frozen checkpoints only: predict_final.py (all 16 checkpoint SHA256 match summary.json; raw JPEG ->
resize_photo -> letterbox, one image per forward pass, no network). Regenerated test CSV vs final_2x2_tiny_small_pseudo.csv:
max |diff| 4.5e-5 (fp16 batch-size effect). Re-predicted OOF ensemble 0.1114936 vs stored 0.1114928.
Cache check: 25 train + 25 test photos re-resized from raw are byte-identical; letterbox pixels identical (max diff 0).
Seed audit: each final member launched once (queue15/16/19), seed 42 for all, no other seeds of these configs exist,
no resume/restart in their logs, last-epoch checkpoints in all 16 folds (best epoch was earlier in 15/16), source hash
53be9b35888b5dfd unchanged. Log: repro_check.log. Command:
  flock gpu.lock python predict_final.py submissions/repro_check.csv --check-oof

## 2026-12-08 17:45 Public 0.12519 (2x2 final) vs handoff 0.12461: diagnosis = transductive pseudo-label memorisation
The pseudo-labelled members were trained on the very test photos they later predict (with teacher labels, train RMSE .019).
Measured (CPU, /tmp/memo.py logic): student-vs-teacher RMS difference is .014-.016 on test photos (seen in training) but
.026-.034 on validation photos (never seen). The submitted 2x2 test prediction is only .0037 RMS away from the plain
teacher ensemble h12_s42+cnxs12_s42, whose OOF is 0.113014 (not 0.111493). So the OOF gain of pseudo-labelling was
measured on photos outside the pseudo pool, but on test every photo was inside it -> the gain did not reach the test set.
This also explains why public did not improve. Lesson: OOF must mimic the test condition.

### Next: cross-half pseudo-labelling (xps). Hypothesis: if no photo is predicted by a model that trained on it, the
pseudo-label gain reaches the test set, and the OOF measures it honestly.
Design (fixed before running): unlabelled pool for fold k = 1628 test photos + fold-k validation photos (teacher labels:
mean of h12_s42 and cnxs12_s42 fold-k models; none saw fold-k labels). Pool split into two halves by sha256(image_id)%2
(seed-free). Run half h trains on fold-k labels + pool half h (weight .5); every val/test photo is predicted by the run of
the OTHER half (xps_combine.py). Same long recipe as h12plTS (LR 1e-4, 12 ep). Val photos of the same page appear in the
pool exactly as same-page test photos do on test, so OOF = test condition.
Stop rule: Tiny combined xh12 must beat h12_s42 (.115989) by >= 1% pooled; otherwise do not run the Small pair.
Honest reference for the submitted model = teacher ensemble 0.113014 (public 0.12519). Goal: honest ensemble <= ~0.1108.

## 2026-12-08 19:30 Student idea check (CPU, sharp_feas.py): explicit letter-sharpness / paper-only input
Native-resolution sharpness statistics (Laplacian variance at full res and at 1024, share surviving the resize, Laplacian
energy in the top-10% gradient tiles = text regions) on the 1794 scored photos. Spearman with the label .27-.49 (sharpness
matters), but with the residual of the honest ensemble h12_s42+cnxs12_s42 only -.02..+.04 (within-fold mean <= .04), and a
cross-fold linear correction from these features makes OOF worse (.11301 -> .11759). The CNN already extracts this
sharpness signal from the 1024 pixels, and the full-res detail lost by the resize does not explain the remaining error
(consistent with the handoff: native-512 detail descriptor residual correlation .998, space-to-depth 2048 worse).
Paper-only crop: the fiducials are painted out and auto-rectification failed in the handoff (5/178), and the photos are
already mostly page. Decision: no GPU run for an extra sharpness / crop channel; GPU stays on cross-half pseudo-labels.

## 2026-12-08 20:55 xh12_s42 (cross-half pseudo, Tiny long recipe) -> 0.111832 honest 4-fold OOF: ACCEPT
(f0 .120954 f1 .111437 f2 .114129 f3 .103130). vs h12_s42 .115989 = -3.6%; better than the contaminated-on-test h12plTS
(.112753 OOF). Hard set (fixed by h12_s42) .3233 -> .3073. Stop rule passed -> Small pair (queue21) started.
Test-condition check on OOF rows (each val photo is in the pool of exactly one of the two half models, as every test photo is):
  routed to the unseen model .111832 | plain mean of both half models .111850 | model that saw the photo .113410.
=> The submission does NOT need id/hash routing: member prediction = plain mean of the 8 fold models (4 folds x 2 halves),
   one image in, frozen weights. Its honest OOF is the "mean of both" number (.111850).
The "seen" number (.1134) ~= teacher level confirms the diagnosis of the 0.12519 public result.

## 2026-12-08 21:50 Status. Small cross-half pair (queue21) running: xcnxs12a_s42 fold0 done, fold1 epoch 3/12
(~45 min/fold for Small -> both halves finish ~03:30). Interim local file (NOT submitted):
submissions/interim_xh12_cnxs12.csv = plain mean (no id routing) of xh12a+xh12b fold models and cnxs12_s42.
Honest OOF .112171 vs .113014 for the teacher pair (the honest level of the 0.12519 submission) = -0.75% only.
xh12 alone (plain mean of halves) .111850 = -1.0%. Plan: final = xh12 + xcnxs12 (both cross-half), equal mean.

## 2026-12-08 22:40 New goal (student): >= 2% better than the 0.12519 submission. Honest OOF reference for it: 0.113014
(teacher pair h12_s42+cnxs12_s42) -> local target <= 0.11075 honest OOF. Public is checked only by the student.
### Horizontal-flip TTA (prediction-time change; tta_eval.py / tta_report.py; mirror = the p=.5 training augmentation)
Mean of the photo and its mirror image, one photo in. Pooled 4-fold OOF plain -> TTA:
  h12_s42 .115989 -> .115601 | cnxs12_s42 .114749 -> .114289 | xh12 (plain mean of halves) .111850 -> .111576
  h12+cnxs12 .113014 -> .112833 | xh12+cnxs12 .112171 -> .111937.  Consistent -0.2..-0.4% on every member: kept.
predict_final.py got --tta (2-image batch of the same photo) and accepts the half runs of cross-half members.
### queue22.sh (declared before xcnxs12 finished): cross-half pseudo round 2, teacher = routed xh12_s42+xcnxs12_s42,
Tiny pair then (stop rule: Tiny r2 plain mean <= .111850*.995) Small pair. Hypothesis: round 2 with a stronger teacher
helped on the 5-ep recipe (pl3t .11735 -> pl4t .11464); with honest cross-half routing it should carry to test.
## 2026-12-09 02:45 xcnxs12_s42 (cross-half pseudo, Small long recipe): routed OOF .112605 (-1.9% vs cnxs12_s42 .114749).
Test condition (plain mean of both half models, no id routing): .111593; with flip TTA .111596.
Honest final candidate xh12 + xcnxs12 (equal mean, plain mean of halves): .111204, with flip TTA .111137
(-1.6% / -1.7% vs .113014, the honest level of the 0.12519 submission). Adding the labelled-only pair h12+cnxs12 is worse (.111789 TTA).
Round 2 (queue22) started 02:30: x2h12a_s42 running.
## 2026-12-09 06:05 x2h12_s42 (round 2 cross-half, teacher = routed xh12+xcnxs12): routed .112040, plain mean of halves
.111465 (-0.34% vs xh12 .111850) -> stop rule (>=0.5%) failed, Small round 2 skipped (plateau, as pl7t on the 5-ep recipe).
With TTA x2h12 .111039. Information: x2h12 + xcnxs12 (TTA) .110820 (-1.94% vs .113014); x2h12+xh12+xcnxs12 .110914.
## 2026-12-09 06:10 queue23: xk12 = xh12 with ImageNet-22k->1k ConvNeXt-T init (official FB checkpoint, MIT,
sha256 7ff80975...; converted to torchvision keys by convert_convnext22k.py, strict load). One change vs xh12_s42.
## 2026-12-09 08:30 Error analysis (CPU, honest OOF of x2h12+xcnxs12 with TTA = .110820)
- Members are highly correlated (residual corr .95-.99), so adding more members of the same kind gains little.
- Fold = family (f0 receipt+table, f1 table, f2 prose+sparse, f3 receipt+twocol). Tables are 39% of SSE. Every member is
  worst on tables/sparse. Per-fold or per-family member weights cannot be used: test families are unknown at prediction
  time, and nested leave-one-fold-out weights were already worse than equal weights (.11777 vs .11457).
- Family bias is small (<= 1.3% of SSE). The error is regression to the mean: true <.6 over-predicted by +.09, >.9 under by -.05.
- New: crude page share (largest bright region / photo): train median .854, test median .785; share <.7 in 16% of train but
  35% of test. OOF rmse rises from .095 (share >.9) to .139 (share <.6). This train/test shift may explain part of the
  OOF (.111) vs public (.125) gap. -> page-crop preprocessing (student idea) screened in queue24 (hc12_s42 vs h12_s42).
Candidate submission (local, not submitted): submissions/xps_x2tiny_small_tta.csv = x2h12 halves + xcnxs12 halves,
flip TTA, equal mean of 16 fold models; honest OOF .110820 (-1.94% vs .113014). Built by make_sub.py from stored test preds.
## 2026-12-09 09:55 xk12_s42 (xh12 + ImageNet-22k->1k ConvNeXt-T init): ACCEPT as member (rule: plain-mean OOF <= xh12 .111850)
routed .112906; plain mean of halves .111458 (TTA .111448) vs xh12 .111850 (TTA .111576) = -0.35%.
Ensembles (equal mean, plain mean of halves, flip TTA): x2h12 + xcnxs12 + xk12 = .110435 (plain .110478)
  = -2.28% vs .113014 (honest OOF level of the 0.12519 submission); first candidate below the 2% target (.11075).
  For info: xh12+xk12 .110757 TTA; xk12+xcnxs12 .110796 TTA.
Members are one per idea: Tiny pseudo round 2 / Small pseudo / Tiny with 22k pretraining; all seed 42, each launched once.
Candidate file (local, NOT submitted): submissions/xps3_x2tiny_small_k22tiny_tta.csv (make_sub.py --tta, 24 fold models,
mean .7183; RMS diff vs the 0.12519 submission .0106, vs previous candidate xps_x2tiny_small_tta .0063).
## 2026-12-09 Public: xps3_x2tiny_small_k22tiny_tta.csv -> 0.12380 (vs 0.12519 submitted earlier = -1.11%; vs best 0.12461 = -0.65%).
First public gain: honest cross-half OOF gains do transfer, but at ~half the size (OOF -2.28% -> public -1.11%).
Target -2% vs 0.12519 = <= 0.12269 public.
## 10:40 hc12_s42 (page crop) partial: fold0 .1315 (h12 .1285, +2.3%), fold1 .1122 (h12 .1133, -0.9%). Running to completion.
### queue25 (declared 10:40, waits for gpu.lock): 22k pretraining for the other members (one change each, see queue25.sh):
 xks12 = xcnxs12 + ConvNeXt-S 22k->1k init (fast.build now loads --weights into TVNet encoder, strict; default runs unchanged);
 xk384 = xk12 with the 22k->1k@384 Tiny checkpoint. convert_convnext22k.py now takes the checkpoint name as argument.
## 11:15 hc12_s42 (page crop) REJECT: fold0 .1315 / fold1 .1122 / fold2 .1235 vs h12 .1285 / .1133 / .1184. Worse on 2 of 3
folds by 2-4%; pooled cannot reach h12 even with a perfect fold3, so fold3 was stopped (run incomplete, not a member).
Cropping removes context (paper edges/size cues) or gives a scale shift the model does not benefit from. GPU -> queue25.
## 2026-12-09 16:30 xks12_s42 (xcnxs12 + ImageNet-22k->1k ConvNeXt-S init): ACCEPT as replacement of xcnxs12
routed .111879; plain mean of halves .110843 (TTA .110691) vs xcnxs12 .111593 (TTA .111596) = -0.67%.
Ensemble x2h12 + xks12 + xk12 (equal mean, plain mean of halves, flip TTA) = .110066 (plain .110157) vs submitted
x2h12+xcnxs12+xk12 .110435 = -0.33%. Local file (NOT submitted): submissions/xps3b_x2tiny_k22small_k22tiny_tta.csv.
queue25 stopped after xks12 (xk384 not run): GPU moved to page rectification (below).

## 2026-12-09 16:40 New direction: page rectification (student-supplied idea from another student's summary; not copied code)
Their summary: corner labels for training photos by SIFT+RANSAC registration to a clean reference photo per page,
a corner detector (ResNet-18 heatmap), the model sees the rectified A4 page (5% margin); same ResNet-18 0.1417 -> 0.1129.
Hypothesis for us: the official label is OCR on the rectified A4 page at 200 DPI; our letterbox spends most pixels on
background and keeps perspective; a rectified page gives ~2-3x more pixels per character at the same compute.
Plan (all fold-safe): (1) corner labels on training photos only (experiments/rect: quad.py classical detector ->
per-page reference chosen by eye from candidates (refs_chosen.py) -> SIFT homography to every photo of the page);
(2) corner detector per fold k trained only on photos outside fold k; every training photo is rectified by the
detector of its own fold (never saw it), test photos by the mean corners of the 4 fold detectors;
(3) screen: h12 recipe (ConvNeXt-T, LR 1e-4, 12 ep) on the rectified cache vs h12_s42 .115989.
## 2026-12-09 18:40 Page rectification pipeline (experiments/rect), status
Corner labels (training photos only): classical page quads (quad.py) -> per page one reference quad chosen BY EYE from
<= 10 candidates (refs_chosen.py; pages 6 and 9 have none) -> SIFT/MAGSAC homography reference -> photo (propagate2.py):
1734/1841 photos labelled, 1669 after plausibility filter. Labels are noisy on curled/held pages.
Round-1 detectors (detector.py: ResNet-34 + FPN, CenterNet corner heatmap + offset, 512 canvas, rotation/scale/photometric
augmentation; detector k trained without fold k): held-out median corner error vs (noisy) labels 4-6%.
Decoding: best plausible 4-of-6 peaks (3-peak parallelogram completion as backup); rectified-page fallback share
train 0.3%, test 0%. Test corners = consensus of the 4 fold detectors (agreeing within 3%, averaged).
Round-2 labels (clean_labels.py): per photo the better of {propagated label, round-1 OOF detector quad, each + classical
edge refinement (refine.py)} by an edge score (edgescore.py: share of side points on a step edge); kept if score >= .15:
1567 labels. Round-2 detectors: held-out median error vs round-2 labels .7-.9%; label-free held-out check
(cmp_rounds.py): edge score median .356 -> .419, r2 better on 41% of photos, r1 better on 14%. -> cache r2.
Rectified cache: 1024x1448 grey page with 5% margin (rectify.py), perspective warp from the full-res JPEG.
### h12r1_s42 (h12 recipe on rectified cache r1), partial: fold0 .1178 vs h12 .1285 (tables .155 -> .135, receipts
.075 -> .087); fold1 in progress. Residual correlation with h12 on fold0 .78 (letterbox members were .95-.99).
Disk: SageMaker volume was full at 17:25 (r1 test cache write crashed; rebuilt). Moved the unused 1536 letterbox caches
to /home/ec2-user/offload_cache and deleted the regenerable crop caches (cache/letterbox_u8/OFFLOADED.txt).
