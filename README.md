# Snap or Retake — final solution

The selected solutions combine SAM2-rectified DINOv2 ViT-B/14 with three CNN configurations. DINO75/CNN25 scored 0.096860 OOF / 0.10745 public; DINO90/CNN10 scored 0.098188 OOF / 0.10705 public. The exact model sources and original weight hashes are preserved in [final_solution](final_solution/PROVENANCE.md).

See [EXPERIMENTS.md](EXPERIMENTS.md) for the research and [docs/REPRODUCING.md](docs/REPRODUCING.md) for full setup, training and verification instructions. The commands below run the integrated final solution.

## Final solution setup and prediction

Use Docker with an NVIDIA GPU supporting native BF16 (tested on RTX5000 Ada), Python 3.11+ on the host, raw course files under `data/raw`, and the original checkpoints. Building environments/downloading weights requires internet; inference runs with networking disabled. SAM2 and DINOv2 source is fetched inside Docker at exact pinned commits, with archive and tested-file SHA-256 verification; upstream repositories are not stored in Git. Versions/hashes are in [dependencies.json](final_solution/dependencies.json). Trained weights remain in the separate checkpoint download, mounted read-only; optional training initializers use the explicit download command in the reproduction guide.

Checkpoint package: **snap-final-checkpoints.tar**, 2,509,383,680 bytes. SHA-256: `e01af825aaa69dbe01884a9e8e2193a2abef0e7861af5fd62b1a6195be847ee6`. The [manifest](final_solution/checkpoints.json) lists all 17 files. **Download link: https://bmeedu-my.sharepoint.com/:u:/r/personal/soma_szatmari_edu_bme_hu/_layouts/15/onedrive.aspx?id=%2Fpersonal%2Fsoma%5Fszatmari%5Fedu%5Fbme%5Fhu%2FDocuments%2Fsnap%2Dor%2Dretake%2Fsnap%2Dfinal%2Dcheckpoints%2Etar&parent=%2Fpersonal%2Fsoma%5Fszatmari%5Fedu%5Fbme%5Fhu%2FDocuments%2Fsnap%2Dor%2Dretake&share=cQpGN1JhMd8fR5Jz6wgAfrTzEgUD5b8rWaK5KqyqRR8a%5FCTyEQ**

```bash
docker build -t snap-final-regression:1 -f final_solution/environment/Dockerfile.regression .
docker build -t snap-final-sam2:1 -f final_solution/environment/Dockerfile.sam2 .
python -m final_solution.weights extract --archive data/work/final_delivery/snap-final-checkpoints.tar --out models/final
python -m final_solution.run verify --raw data/raw --weights models/final --work data/work/final_verify
python -m final_solution.run predict --raw data/raw --weights models/final --work data/work/final_prediction
```

The last command generates fresh image-derived caches, computes each model once, and writes both `submission_dino75_cnn25.csv` and `submission_dino90_cnn10.csv` in the work folder. Omit `--limit` for the full 1,628-photo submission. Use a fresh work directory for changed inputs, source or environments. Predictions and images are ignored by Git.

The short inference/training smoke test and actual full training commands are in the reproduction guide. On the current server's Docker-snap installation only, append `--driver-host-root /var/lib/snapd/hostfs` to work around its broken NVIDIA runtime paths; normal Docker installations use the default GPU runtime.

## Dataset setup

Download the released course training data and competition test data before running the offline pipeline. Place the supplied files in this layout (or pass the equivalent folder with `--raw`):

```text
data/raw/train.csv
data/raw/train/<image_id>.jpg
data/raw/sample_submission.csv
data/raw/test/<image_id>.jpg
```

Inference requires only `sample_submission.csv` and the 1,628 test photographs. Training/smoke training also requires `train.csv` and all 1,841 training photographs. Keep the original table order and `group_strict` metadata. The pipeline computes the official four folds from the complete training table; metadata and labels are never test-time model inputs. Human annotation files are not used by the final solution.

Treat raw data and original checkpoints as read-only. Generated outputs belong in a new work directory. Existing `data/work` also contains private research archives: do not delete the whole directory to clear a generated cache. See [data/README.md](data/README.md).

## Training, verification and experiment records

[docs/REPRODUCING.md](docs/REPRODUCING.md) documents the four supported training configurations, disposable smoke tests and ID-aligned prediction comparison. [EXPERIMENTS.md](EXPERIMENTS.md) preserves the complete research record and its configuration links. Historical configuration records are retained for documentation; removed historical runners are not advertised as executable.

The final entry point does not depend on root `src/`, `scripts/`, the original Dockerfile/Compose files or their requirements. Model-specific helpers live within `final_solution/historical/`. Only the two Dockerfiles under `final_solution/environment/` are supported.

## Reference attribution

This project builds on the course-provided **Snap or Retake reference solution** and its image preparation, strict-fold, loss and training helpers. The final backbones come from torchvision and the pinned official SAM2/DINOv2 sources. [Source provenance and license notices](final_solution/PROVENANCE.md) identify these dependencies and the selected experiment rows. The course reference implementation remains in Git history; its obsolete setup/course instructions are not the final solution's commands.
