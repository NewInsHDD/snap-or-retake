# Reproduction guide

This guide covers the supported final solution only. Historical experiment configurations and results are documentation records; only the final-solution commands below are supported. No full retraining is required for checkpoint-based inference.

## Final solution

The selected submissions remain DINO90/CNN10 (row 53; public 0.10705) and DINO75/CNN25 (row 51; public 0.10745). `final_solution/run.py` is the documented entry point. Project sources, upstream license notices, pinned dependency revisions and checkpoint hashes are included. Docker builds fetch the upstream implementations; datasets and learned weights are supplied separately.

### Dependency and prediction contract

| Component | Rows / configuration | Required historical implementation | Checkpoint contract |
|---|---|---|---|
| MobileNetV3-Large, 1536 px | [27](../configs/experiments/27_mobilenet1536/config.yaml) | Its original model class and `train_fold.py`/inference source, ImageNet V2 initialization | Four `mobile1536_fold<K>_seed42.pt` |
| Partially fine-tuned ConvNeXt-Tiny, 1536 px | [30](../configs/experiments/30_convnext1536_partial/config.yaml) | Its original `train_fold.py` and model/data source, `train_from=2` | Four `convnext1536_fold<K>_seed42.pt` |
| Fully fine-tuned ConvNeXt-Tiny, 1024 px | [32](../configs/experiments/32_convnext1024_full/config.yaml), [36 TTA](../configs/experiments/36_convnext1024_mirror_tta/config.yaml) | Original full model, LR 0.0003; original/mirror probability inference in `worker.py` | Four `convnext1024_fold<K>_seed42.pt`; do not substitute row 35 |
| Frozen automatic rectification | [preprocessing record](../configs/preprocessing/automatic_rectification/config.yaml) | Original automatic SAM2 v1 mask ranking, geometry and fallback implementation plus upstream SAM2.1 Hiera Small | `sam2.1_hiera_small.pt`, exact original hash in weight manifest |
| Rectified DINOv2 ViT-B/14 | [50](../configs/experiments/50_rectified_dinov2/config.yaml) | Original `core99.py` / `train99.py`, Docker-fetched DINOv2 and fresh preprocessing in `worker.py` | Four `dinov2b14_fold<K>_epoch12.pt`; official pretrained initializer additionally required for retraining |
| Final probability ensembles | [37 CNN](../configs/experiments/37_cnn_mirror_blend/config.yaml), [51](../configs/experiments/51_dino75_cnn25/config.yaml), [53](../configs/experiments/53_dino90_cnn10/config.yaml) | Exact original final inference/combination implementation | No additional trained weights |

The checkpoint archive contains 16 original trained regressors (four per configuration) and frozen SAM2 weights. The regressor files total 2,324,932,552 bytes and SAM2 adds 184,416,285 bytes. The archive is `snap-final-checkpoints.tar`, **2,509,383,680 bytes**, SHA-256 `e01af825aaa69dbe01884a9e8e2193a2abef0e7861af5fd62b1a6195be847ee6`. Download it using the unchanged [OneDrive link in README](../README.md#checkpoints), save it at `data/work/final_delivery/snap-final-checkpoints.tar`, and run the documented extraction/verification commands. The [checkpoint manifest](../final_solution/checkpoints.json) records every file's identity. Optimizer/resume states are not needed for inference. Three separately downloadable public initialization files are required only for training; their URLs/hashes are in the same manifest.

For each image, average the four fold probabilities for each component. For the 1024 px ConvNeXt only, average original and horizontally mirrored preprocessed views as probabilities, not logits. Preserve its FP16 inference, float32 sigmoid and float64 view/fold averaging. Use:

```text
CNN = 0.50 * partial_ConvNeXt1536 + 0.30 * full_ConvNeXt1024_TTA + 0.20 * MobileNet1536
DINO75/CNN25 = 0.75 * rectified_DINO + 0.25 * CNN
DINO90/CNN10 = 0.90 * rectified_DINO + 0.10 * CNN
```

The final DINO input is grayscale `[N, 1, 1092, 770]`: rectify or deterministically fall back to a 1024-wide/1448-high page, area-resize to 770-wide/1089-high, then pad one pixel above and two below. Repeat grayscale to RGB and apply ImageNet normalization. Keep the original SAM2 v1 geometry, 2% margin and fallback rules; later strict-geometry and manual-exclusion research is not part of this final policy. Geometry uses the current photograph only, without IDs, reference pages or OCR.

CNN training uses the saved 12-epoch/seed-42 recipe, effective batch 32, LR 0.0003, weight decay 0.01 and each original freezing policy. DINO uses continuous-target BCE, head LR 0.001, last-block LR 0.0001, layer-wise decay 0.75, weight decay 0.05 with bias/LayerNorm exclusions, gradient clipping 1, native BF16, effective/microbatch 32, 12 epochs and final-epoch checkpoints. The original CNN/DINO and SAM2 environments differ; their version records must be restored separately rather than silently combined.

### Actual setup, inference and training commands

Run the [checkpoint and prediction commands in README](../README.md#checkpoints). Host arguments are explicit: `--raw` points to `train.csv`, `sample_submission.csv`, `train/` and `test/`; `--weights` points to the extracted manifest tree; `--work` is a new ignored output directory. Inference only needs the test images and sample CSV. `verify` hashes all 17 weights before any inference. Both Dockerfiles were built from the verified checkout. SAM2 and DINOv2 archives are downloaded only at image-build time, pinned by full commit and archive SHA-256 in `final_solution/dependencies.json`. The build also verifies every source file used by the tested implementation (38 SAM2 files and 147 DINOv2 files). Source lives under `/opt/sam2` and `/opt/dinov2` inside the images. These cloned-source equivalents are absent from the Git checkout; license notices remain under `final_solution/licenses/`. No upstream source download occurs during prediction. Weights remain outside the images and Git, in the verified read-only weight mount.

`predict` creates raw-derived CNN JPEG caches and automatic SAM2/DINO PNG caches, loads all four folds of each configuration, and writes both blends. It uses no stored predictions, historical caches, reviewed image-ID lists or human annotations. Containers have `--network none`, read-only source/raw/weight mounts and no automatic image pulls. SHA-256 input markers and source/environment identity guard work-directory reuse. The only numerical CSV round trips retained are those in the original averaging/assembly behavior.

For training, download the three verified public initializers explicitly before offline execution. They are additional to the 17-file inference archive. `checkpoints.json` records their original URLs and full hashes; no training API silently downloads them.

```bash
python -m final_solution.weights download-initialization --out models/final
python -m final_solution.run smoke --raw data/raw --weights models/final --work data/work/final_smoke --limit 32
```

`smoke` runs all 16 checkpoints on the first 32 test photographs, exercises original SAM2 geometry and fallback, generates both diagnostic blends, and performs a separate disposable forward/backward/update/validation/save/reload check for each backbone on strict fold 0. It uses 32 training photographs from the other folds and two held-out photographs, with the original augmentation, model construction, loss, optimizer groups and numerical precision. Its single update uses the configured base learning rates to verify a measurable update; it is not a shortened scored experiment or a replacement for the full warmup/cosine schedule. Smoke checkpoints are isolated from the original weights.

Full training calls the preserved original `train_fold.py` / `train99.py` scripts, retaining the original 12-epoch warmup/cosine schedule, effective batch 32, final-epoch policy, and training RMSE schedule. Prepare fresh caches for training and test photographs once, then train each configuration/fold independently:

```bash
python -m final_solution.run prepare-training --raw data/raw --weights models/final --work data/work/final_training
python -m final_solution.run train --model mobile --fold 0 --raw data/raw --weights models/final --work data/work/final_training
python -m final_solution.run train --model convnext1536 --fold 0 --raw data/raw --weights models/final --work data/work/final_training
python -m final_solution.run train --model convnext1024 --fold 0 --raw data/raw --weights models/final --work data/work/final_training
python -m final_solution.run train --model dino --fold 0 --raw data/raw --weights models/final --work data/work/final_training
```

Repeat with folds 1/2/3 for complete retraining. The fold mapping is recomputed by the original `assign_folds` on the complete 1,841-row released table before selection. Each invocation writes `training_<model>_fold<K>/`; existing training outputs are refused. Original checkpoint mounts remain read-only. Full retraining from scratch was not part of the clean-clone verification.

The default images are `snap-final-regression:1` and `snap-final-sam2:1`; override with `--regression-image` / `--sam-image` only deliberately and use a new work directory. On the current Docker-snap server, append `--driver-host-root /var/lib/snapd/hostfs`. This supplies read-only driver libraries and GPU device nodes through `runc`; it changes no host configuration, precision or model settings. It is unnecessary with a normal functioning NVIDIA container runtime.

## Full inference reproduction

On 2026-12-11, both selected submissions were generated from a fresh `main` checkout of **`08364a37920a3fe70cecd54e219dfcadc5ef4dfe`**, cloned from `snap-or-retake-08364a3.bundle`. Both Docker environments built successfully. All 17 original checkpoint files passed size/SHA-256 verification before and after prediction; the checkpoint archive also matched the recorded size/hash.

The full command ran without `--limit`, offline, from released raw photographs and a fresh work directory. Original submission CSVs were outside inference mounts and used only afterwards for comparison. No historical image cache, precomputed prediction, manual geometry correction or retraining was used. All 1,628 test photographs produced outputs for every fold/component and both final submissions, with unique IDs in sample order and finite probabilities in [0,1].

Automatic geometry accepted 1,610 rectifications. Ten geometry/unreliability cases and eight no-candidate/geometry-failure cases used the same deterministic original-image fallback; these were policy outcomes, not fatal runtime errors. Fresh rectified and DINO input images covered all 1,628 photographs.

| Submission | Maximum absolute difference | Mean absolute difference | RMS difference | Differing rows / 1,628 |
|---|---|---|---|---|
| DINO75/CNN25 | 1.1102230246251565e-16 | 1.6366924195948254e-18 | 1.2305464939284878e-17 | 35 |
| DINO90/CNN10 | 1.1102230246251565e-16 | 6.30808536718839e-19 | 7.752198751854236e-18 | 13 |

Every differing prediction was exactly one float64 ULP apart. Both strict `--atol 0` comparisons returned exit code 1: the CSVs are **not byte-for-byte identical**. Numerical reproduction succeeded to floating-point precision. Read-only checks of CSV parsing/round trips and CNN addition orders did not establish the precise historical operation responsible for the last-bit differences. No predictions, ensemble formulas, original checkpoints or default tolerances were changed to force a match.

| Submission | Original Kaggle CSV SHA-256 | Reproduced CSV SHA-256 |
|---|---|---|
| DINO75/CNN25 | `e98e1bf18cb9ef9a4a3e841b724dc1caebf1c0ca9e0eb485bbbcc2c724ee2765` | `c8fc3e2653140cd04de4ecbe7bb629ca410554491552d310c6c48cb09f793462` |
| DINO90/CNN10 | `294770f6fd4d981e8c9ca059a9242b31e3a4e7890d8b74fa0498f873e0993058` | `c68152c67c01093f8a9f1a2ba555d59f1917e570431bbae15cfec6f68917f347` |

Nearest-index absolute-difference quantiles at 0/50/90/95/99/100 percent were `0, 0, 0, 0, 1.1102230246251565e-16, 1.1102230246251565e-16` for DINO75 and `0, 0, 0, 0, 0, 1.1102230246251565e-16` for DINO90. There were 1,593 and 1,615 exactly equal predictions respectively.

Recorded image identities were regression `sha256:782975f264ba2aaa238549318612f43cb698396f841bcb636540b7d586025417` and SAM2 `sha256:e8e9969f1a48bc38203334f362f41bad2cf6b144effe1cfd65e70e4e87dea859`. Clean-clone builds reused layers previously built with `--no-cache` from byte-identical source. Inference used the machine-specific Docker-snap workaround described above. Post-run checks confirmed source, released inputs and original checkpoint hashes unchanged.

The clean-clone test verified **full inference from original checkpoints**, not full training from scratch. Earlier, separate smoke tests checked all four training configurations: pretrained initialization, data loading, head/backbone updates, validation and checkpoint save/reload. Reloaded validation predictions matched exactly. Full twelve-epoch/four-fold retraining was not rerun for acceptance.

To compare a reproduction with a separately retained original CSV:

```bash
python -m final_solution.compare ACTUAL.csv --reference ORIGINAL.csv --out data/work/comparison_strict.json
```

The default absolute tolerance is zero. A separate diagnostic may specify `--atol 1e-12` and a different report filename; both verified replays satisfy that numerical bound. Preserve the strict report as well. Original Kaggle CSVs are verification references and are not distributed in this repository or used by inference.

## Dependency boundaries

The supported entry points are `final_solution.run`, `final_solution.weights` and `final_solution.compare`. The host launcher uses Python's standard library. Inside Docker, each configuration imports its own `src` package under `final_solution/historical/<model>/source/`; these imports do not refer to a root `src/` directory. The model-local data, normalization, losses, optimizers and full training scripts are retained. The generic checkpoint dispatchers were narrowed to their selected model constructors; constructor arguments and checkpoint loading are unchanged.

`worker.py` implements the selected TTA/blend policy directly. Runtime dependencies are contained in `final_solution/` and the pinned Docker environments. Earlier reference implementations remain in Git history; the supported commands are those above.

Required environment packages are pinned in `final_solution/environment/requirements.txt` and the two final Dockerfiles. SAM2's unchanged segmentation helper imports its ONNX support module, so `onnx92.py` and `onnxruntime` remain installed even though the final policy uses automatic SAM2 rather than guided ONNX geometry. No ONNX model weights or guided geometry are used. Training initializers and the 17 final weights remain external, verified dependencies.

## Historical experiment configuration records

All 54 configuration links in [EXPERIMENTS.md](../EXPERIMENTS.md) are preserved, including reference/unsuccessful runs and supporting teacher/preprocessing records. They describe the original settings and formulas; a YAML record does not imply that an executable historical implementation is shipped.

The supported final trained configurations are rows 27, 30, 32 and 50. Rows 36/37/51/53 describe the final mirror/CNN/blend prediction policies. Other rows, including unselected ratios and research branches, are documentation-only in this final checkout. The original root reference implementation remains available in Git history. Exact executable code and checkpoints are not promised for every historical experiment.

Strict OOF, partial-fold/subset and transductive research distinctions remain in EXPERIMENTS.md. Archived pseudo-label research is not part of final prediction. No labels, historical predictions, per-ID geometry corrections or other test photographs are needed to predict a given image.
