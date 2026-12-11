# Reproduction guide

This guide covers the supported final solution only. Historical experiment configurations and results remain documented, but their removed runners are not executable commands in this checkout. No full retraining is required for checkpoint-based inference.

## A. Final solution — integrated implementation

The selected submissions remain DINO90/CNN10 (row 53; public 0.10705) and DINO75/CNN25 (row 51; public 0.10745). `final_solution/run.py` is the documented entry point. Original project sources, upstream license notices, dependency revisions and checkpoint hashes are included; upstream repositories, dataset photographs and learned weights are supplied separately.

### Dependency and prediction contract

| Component | Rows / configuration | Required historical implementation | Checkpoint contract |
|---|---|---|---|
| MobileNetV3-Large, 1536 px | [27](../configs/experiments/27_mobilenet1536/config.yaml) | Its original model class and `train_fold.py`/inference source, ImageNet V2 initialization | Four `mobile1536_fold<K>_seed42.pt` |
| Partially fine-tuned ConvNeXt-Tiny, 1536 px | [30](../configs/experiments/30_convnext1536_partial/config.yaml) | Its original `train_fold.py` and model/data source, `train_from=2` | Four `convnext1536_fold<K>_seed42.pt` |
| Fully fine-tuned ConvNeXt-Tiny, 1024 px | [32](../configs/experiments/32_convnext1024_full/config.yaml), [36 TTA](../configs/experiments/36_convnext1024_mirror_tta/config.yaml) | Original full model, LR 0.0003; original/mirror probability inference in `worker.py` | Four `convnext1024_fold<K>_seed42.pt`; do not substitute row 35 |
| Frozen automatic rectification | [preprocessing record](../configs/preprocessing/automatic_rectification/config.yaml) | Original automatic SAM2 v1 mask ranking, geometry and fallback implementation plus upstream SAM2.1 Hiera Small | `sam2.1_hiera_small.pt`, exact original hash in weight manifest |
| Rectified DINOv2 ViT-B/14 | [50](../configs/experiments/50_rectified_dinov2/config.yaml) | Original `core99.py` / `train99.py`, Docker-fetched DINOv2 and fresh preprocessing in `worker.py` | Four `dinov2b14_fold<K>_epoch12.pt`; official pretrained initializer additionally required for retraining |
| Final probability ensembles | [37 CNN](../configs/experiments/37_cnn_mirror_blend/config.yaml), [51](../configs/experiments/51_dino75_cnn25/config.yaml), [53](../configs/experiments/53_dino90_cnn10/config.yaml) | Exact original final inference/combination implementation | No additional trained weights |

The final solution needs 16 original trained regressor checkpoints, four per configuration, plus frozen SAM2 weights. All 17 original files were freshly verified by size/SHA-256 and packaged; the 2,509,383,680-byte archive was copied to the local delivery folder and its SHA-256 verified again. The regressor files total 2,324,932,552 bytes and SAM2 adds 184,416,285 bytes. The archive hash and per-file manifest are in `final_solution/checkpoints.json`. Optimizer/resume states are not needed for inference. Three separately downloadable public initialization files are required only for training; their URLs/hashes are in the same manifest. The checkpoint share page is linked in README; download the archive in a browser and verify its recorded hash.

For each image, average the four fold probabilities for each component. For the 1024 px ConvNeXt only, average original and horizontally mirrored preprocessed views as probabilities, not logits. Preserve its FP16 inference, float32 sigmoid and float64 view/fold averaging. Use:

```text
CNN = 0.50 * partial_ConvNeXt1536 + 0.30 * full_ConvNeXt1024_TTA + 0.20 * MobileNet1536
DINO75/CNN25 = 0.75 * rectified_DINO + 0.25 * CNN
DINO90/CNN10 = 0.90 * rectified_DINO + 0.10 * CNN
```

The final DINO input is grayscale `[N, 1, 1092, 770]`: rectify or deterministically fall back to a 1024-wide/1448-high page, area-resize to 770-wide/1089-high, then pad one pixel above and two below. Repeat grayscale to RGB and apply ImageNet normalization. Keep the original SAM2 v1 geometry, 2% margin and fallback rules; later strict-geometry and manual-exclusion research is not part of this final policy. Geometry uses the current photograph only, without IDs, reference pages or OCR.

CNN training uses the saved 12-epoch/seed-42 recipe, effective batch 32, LR 0.0003, weight decay 0.01 and each original freezing policy. DINO uses continuous-target BCE, head LR 0.001, last-block LR 0.0001, layer-wise decay 0.75, weight decay 0.05 with bias/LayerNorm exclusions, gradient clipping 1, native BF16, effective/microbatch 32, 12 epochs and final-epoch checkpoints. The original CNN/DINO and SAM2 environments differ; their version records must be restored separately rather than silently combined.

### Actual setup, inference and training commands

Run the setup and full prediction commands at the top of README. Host arguments are explicit: `--raw` points to `train.csv`, `sample_submission.csv`, `train/` and `test/`; `--weights` points to the extracted manifest tree; `--work` is a new ignored output directory. Inference only needs the test images and sample CSV. `verify` hashes all 17 weights before any inference. Both Dockerfiles were built from this candidate on the server. SAM2 and DINOv2 archives are downloaded only at image-build time, pinned by full commit and archive SHA-256 in `final_solution/dependencies.json`. The build also verifies every source file used by the tested implementation (38 SAM2 files and 147 DINOv2 files). Source lives under `/opt/sam2` and `/opt/dinov2` inside the images. These cloned-source equivalents are absent from the Git checkout; license notices remain under `final_solution/licenses/`. No upstream source download occurs during prediction. Weights remain outside the images and Git, in the verified read-only weight mount.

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

Repeat with folds 1/2/3 for complete retraining. The fold mapping is recomputed by the original `assign_folds` on the complete 1,841-row released table before selection. Each invocation writes `training_<model>_fold<K>/`; existing training outputs are refused. Original checkpoint mounts remain read-only. Full retraining has not been performed in this integration stage.

The default images are `snap-final-regression:1` and `snap-final-sam2:1`; override with `--regression-image` / `--sam-image` only deliberately and use a new work directory. On the current Docker-snap server, append `--driver-host-root /var/lib/snapd/hostfs`. This supplies read-only driver libraries and GPU device nodes through `runc`; it changes no host configuration, precision or model settings. It is unnecessary with a normal functioning NVIDIA container runtime.

### Verification status and clean-checkout acceptance

Both documented environments were built and tested on RTX5000 Ada. The final fresh-environment smoke test matched all 16 per-fold component prediction files on 32 test photographs. All 66 checked original-image rectifications and DINO input-cache PNGs matched exactly, including a real deterministic fallback. DINO75 blend probabilities matched exactly; DINO90 differed in one value by one float64 ULP (maximum 1.1102230246251565e-16, mean 3.469446951953614e-18, RMS 1.962615573354719e-17). No component-level discrepancy was found. All four training checks changed both head and backbone and reloaded validation predictions exactly. The real checkpoint extraction and three-initializer download commands also passed. A further complete smoke test rebuilt both images from pinned upstream downloads with no bundled repositories present in the checkout, and repeated the same prediction, geometry and training-update results. Detailed evidence is preserved privately.

The complete 1,628-photo raw-image replay is the next clean-checkout acceptance test. It has not yet been claimed as complete. After reviewing/committing this candidate, use a fresh clone, extract the verified archive, provide raw test photographs, build the two images, and run `predict` with a new work directory and no `--limit`. Compare the generated files with the original submissions using `final_solution/compare.py` (verification only; never imported by inference). Expected hashes:

- DINO75: `e98e1bf18cb9ef9a4a3e841b724dc1caebf1c0ca9e0eb485bbbcc2c724ee2765`.
- DINO90: `294770f6fd4d981e8c9ca059a9242b31e3a4e7890d8b74fa0498f873e0993058`.

If hashes differ, compare ID-aligned probabilities and component outputs, reporting maximum/mean absolute difference, RMS difference and quantiles. Do not silently relax the tolerance. The checkpoint share page is linked in README; verify the downloaded archive against the recorded size/hash and per-file manifest.

## Dependency boundaries

The supported entry points are `final_solution.run`, `final_solution.weights` and `final_solution.compare`. The host launcher uses Python's standard library. Inside Docker, each configuration imports its own `src` package under `final_solution/historical/<model>/source/`; these imports do not refer to a root `src/` directory. The model-local data, normalization, losses, optimizers and full training scripts are retained. The generic checkpoint dispatchers were narrowed to their selected model constructors; constructor arguments and checkpoint loading are unchanged.

The final pipeline does not consume root `scripts/`, the original Docker/Compose files, root requirements, notebook builders or any private research folder. Standalone historical mirror/blend scripts are also unnecessary: `worker.py` implements the selected TTA/blend policy directly. The original source versions and removed historical commands are preserved in Git history and private recovery archives.

Required environment packages are pinned in `final_solution/environment/requirements.txt` and the two final Dockerfiles. SAM2's unchanged segmentation helper imports its ONNX support module, so `onnx92.py` and `onnxruntime` remain installed even though the final policy uses automatic SAM2 rather than guided ONNX geometry. No ONNX model weights or guided geometry are used. Training initializers and the 17 final weights remain external, verified dependencies.

## Historical experiment configuration records

All 54 configuration links in [EXPERIMENTS.md](../EXPERIMENTS.md) are preserved, including reference/unsuccessful runs and supporting teacher/preprocessing records. They describe the original settings and formulas; a YAML record does not imply that an executable historical implementation is shipped.

The supported final trained configurations are rows 27, 30, 32 and 50. Rows 36/37/51/53 describe the final mirror/CNN/blend prediction policies. Other rows, including unselected ratios and research branches, are documentation-only in this final checkout. The original root reference implementation remains available in Git history. Restore a compatible historical revision and its artifacts deliberately if historical reruns are needed; they are outside these final-solution commands.

Strict OOF, partial-fold/subset and transductive research distinctions remain in EXPERIMENTS.md. Archived pseudo-label research is not part of final prediction. No labels, historical predictions, per-ID geometry corrections or other test photographs are needed to predict a given image.

