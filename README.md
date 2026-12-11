# Snap or Retake

Predict document-photograph usability, the OCR-derived training target `1 - CER`, from the photograph alone. The selected solution combines a SAM2-rectified DINOv2 ViT-B/14 regressor with three CNN configurations. Prediction uses frozen weights, runs offline and does not run OCR.

| Selected submission | OOF RMSE | Public RMSE |
|---|---|---|
| DINO75/CNN25 | 0.096860 | 0.10745 |
| DINO90/CNN10 | 0.098188 | 0.10705 |

Each configuration averages its four fold predictions. Only the fully fine-tuned 1024 px ConvNeXt averages original and horizontally mirrored probabilities:

```text
CNN = 0.50 * partial_ConvNeXt1536 + 0.30 * full_ConvNeXt1024_TTA + 0.20 * MobileNet1536
DINO75/CNN25 = 0.75 * rectified_DINO + 0.25 * CNN
DINO90/CNN10 = 0.90 * rectified_DINO + 0.10 * CNN
```

## Requirements and dataset

Use Python 3.11+ on the host, Docker and an NVIDIA GPU with native BF16 support. Verification used RTX5000 Ada (32 GB). Python/model dependencies are installed inside the two Docker images. Run commands from the repository root.

Download the released course dataset and competition test files separately and arrange them as follows, or pass an equivalent directory with `--raw`:

```text
data/raw/sample_submission.csv
data/raw/test/<image_id>.jpg
data/raw/train.csv
data/raw/train/<image_id>.jpg
```

Inference needs the sample CSV and 1,628 test photographs. Training also needs the complete training CSV and 1,841 training photographs. Original `group_strict` metadata determines the training folds; metadata and labels are not inference inputs. See [data setup](data/README.md).

## Checkpoints

[Download snap-final-checkpoints.tar](https://bmeedu-my.sharepoint.com/:u:/r/personal/soma_szatmari_edu_bme_hu/_layouts/15/onedrive.aspx?id=%2Fpersonal%2Fsoma%5Fszatmari%5Fedu%5Fbme%5Fhu%2FDocuments%2Fsnap%2Dor%2Dretake%2Fsnap%2Dfinal%2Dcheckpoints%2Etar&parent=%2Fpersonal%2Fsoma%5Fszatmari%5Fedu%5Fbme%5Fhu%2FDocuments%2Fsnap%2Dor%2Dretake&share=cQpGN1JhMd8fR5Jz6wgAfrTzEgUD5b8rWaK5KqyqRR8a%5FCTyEQ) from the existing OneDrive sharing link and save it as `data/work/final_delivery/snap-final-checkpoints.tar` (create the directory first).

- Size: **2,509,383,680 bytes**.
- SHA-256: `e01af825aaa69dbe01884a9e8e2193a2abef0e7861af5fd62b1a6195be847ee6`.
- Contents: 16 trained regressor checkpoints and the frozen SAM2 checkpoint. The [manifest](final_solution/checkpoints.json) lists every file's size/hash.

```bash
python -m final_solution.weights extract --archive data/work/final_delivery/snap-final-checkpoints.tar --out models/final
python -m final_solution.run verify --raw data/raw --weights models/final --work data/work/final_verify
```

Extraction verifies the archive and each checkpoint. The original weights remain read-only during inference. Optional public initializers for training are downloaded separately, as documented in the reproduction guide.

## Build and reproduce both submissions

```bash
docker build -t snap-final-regression:1 -f final_solution/environment/Dockerfile.regression .
docker build -t snap-final-sam2:1 -f final_solution/environment/Dockerfile.sam2 .
python -m final_solution.run predict --raw data/raw --weights models/final --work data/work/final_prediction
```

Setup requires internet. Docker builds fetch SAM2/DINOv2 at the exact revisions and archive/source hashes in [dependencies.json](final_solution/dependencies.json). Inference containers have networking disabled and generate fresh image-derived caches. Use a fresh `--work` directory; omit `--limit` for all test photographs.

The command computes shared components once and writes `submission_dino75_cnn25.csv` and `submission_dino90_cnn10.csv` in the work directory, with 1,628 rows in sample order. On the tested Docker-snap host only, append `--driver-host-root /var/lib/snapd/hostfs`; this is a machine-specific workaround, not a general requirement.

## Reproduction results

Full inference was reproduced on 2026-12-11 from a fresh Git-bundle checkout of commit `08364a37920a3fe70cecd54e219dfcadc5ef4dfe`. Both Docker builds succeeded, all 17 original weights passed SHA-256 verification, and both submissions were generated offline from raw photographs and fresh caches.

| Submission | Maximum absolute difference | RMS difference | Differing rows / 1,628 |
|---|---|---|---|
| DINO75/CNN25 | 1.1102230246251565e-16 | 1.2305464939284878e-17 | 35 |
| DINO90/CNN10 | 1.1102230246251565e-16 | 7.752198751854236e-18 | 13 |

Every differing value was exactly one float64 ULP apart. Numerical reproduction succeeded to floating-point precision; strict zero-tolerance comparisons failed and CSV hashes differ. The exact historical operation causing the last-bit differences was not established. [Detailed verification and original/reproduced hashes](docs/REPRODUCING.md#full-inference-reproduction) are documented separately.

This verifies inference from original checkpoints, not full training from scratch. Separate training smoke tests checked initialization, updates, validation and checkpoint reload for all four regression configurations. Full training commands are in [docs/REPRODUCING.md](docs/REPRODUCING.md).

## Experiment history and attribution

[EXPERIMENTS.md](EXPERIMENTS.md) is a selected experiment history, including negative results and methodological limitations. All linked configuration records are retained; executable code for every historical experiment is not promised. The selected final implementation and training commands are documented in the reproduction guide.

The data, fold, loss and training helpers build on the course-provided Snap or Retake reference solution. Model sources, public pretrained initialization and licenses are identified in [PROVENANCE.md](final_solution/PROVENANCE.md).
