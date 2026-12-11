# Source and pretrained-model provenance

The final solution uses the following resources. Public initializers are used for training; checkpoint-based inference loads the original trained regressors and frozen SAM2 weights from the verified [checkpoint manifest](checkpoints.json).

| Resource | Exact variant / role |
|---|---|
| [torchvision](https://github.com/pytorch/vision) | ConvNeXt-Tiny `IMAGENET1K_V1`; MobileNetV3-Large `IMAGENET1K_V2`. Initialization for the CNN regressors. |
| [DINOv2](https://github.com/facebookresearch/dinov2) | Standard non-register `dinov2_vitb14`, pretrained on LVD-142M; fully fine-tuned rectified-image regressor. |
| [SAM2](https://github.com/facebookresearch/sam2) | SAM 2.1 Hiera Small, `sam2.1_hiera_small.pt`; frozen automatic segmentation and image-only geometric rectification. |
| Course reference solution | Image preparation, strict-fold assignment, loss and training helpers adapted from the provided Snap or Retake reference. |

## Implementation mapping

| Source under final_solution | Function | Experiment row |
|---|---|---|
| historical/27_mobilenet1536 | MobileNetV3-Large, 1536 px | 27 |
| historical/30_convnext1536_partial | Partially fine-tuned ConvNeXt-Tiny, 1536 px | 30 |
| historical/32_convnext1024_full | Fully fine-tuned ConvNeXt-Tiny, 1024 px; LR 0.0003 | 32 |
| worker.py: predict | Original/mirror probability averaging | 36 |
| historical/automatic_rectification | Automatic SAM2 geometry and fallback | Preprocessing for 50 |
| historical/50_rectified_dinov2 | Rectified DINOv2 ViT-B/14 | 50 |
| worker.py: blend | Fixed weighted CNN and final DINO/CNN blends | 37, 51, 53 |

[source_manifest.json](source_manifest.json) records retained source hashes and constructor adaptations. The selected network, preprocessing, loss, optimizer and training implementations retain their recorded behavior. The checkpoint dispatchers support the selected model constructors; constructor arguments and checkpoint loading are unchanged.

## Upstream revisions and licenses

SAM2 uses commit `2b90b9f5ceec907a1c18123530e92e794ad901a4`; DINOv2 uses `7764ea0f912e53c92e82eb78a2a1631e92725fc8`. [dependencies.json](dependencies.json) pins archive SHA-256 and the tested upstream source-file hashes. Docker builds download/verify these sources into `/opt/sam2` and `/opt/dinov2`; prediction does not download them.

License notices are retained for [SAM2](licenses/SAM2_LICENSE), [DINOv2](licenses/DINOV2_LICENSE) and its embedded [CLIP code](licenses/CLIP_LICENSE). The [DINO initializer provenance](historical/50_rectified_dinov2/licenses/pretrained_weights_manifest.json) and checkpoint manifest identify the original weights.

Model-local `src` packages supply the final helpers independently of the original root reference pipeline. The adapter exposes explicit raw-data, cache, checkpoint and output paths. Historical settings may record their original paths as provenance; runtime input/output locations come from the documented command arguments.

Exploratory resources and historical model settings are discussed in [the selected experiment history](../EXPERIMENTS.md). They are distinct from the dependencies of the selected final submissions. No model is declared used solely because it was downloaded or considered.
