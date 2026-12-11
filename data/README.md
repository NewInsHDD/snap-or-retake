# Dataset and work directories

Obtain the released course files separately; no photographs or per-image predictions belong in Git. From the repository root:

```text
data/raw/train.csv                   original labels and training metadata (1,841 rows)
data/raw/train/<image_id>.jpg        training photographs
data/raw/sample_submission.csv       test image IDs and required output order (1,628 rows)
data/raw/test/<image_id>.jpg         test photographs
data/work/<new_run>/                fresh generated caches, predictions and verification
```

Inference requires only the test photographs and sample CSV. Training also needs the full training CSV/images. Pass another raw-data directory using `--raw` when necessary. Treat the raw files as read-only; the final launcher generates its own image-derived caches inside its explicit `--work` directory. No original historical cache or prediction table is an inference input.

The original model archive belongs outside Git; extract it under `models/final/` using the command in [README.md](../README.md#final-solution-setup-and-prediction). All original checkpoints and private research archives must be preserved. In particular, existing `data/work` contains research notes and recovery archives, so deleting the entire directory is unsafe. Clear only a deliberately selected disposable output directory when appropriate.

See [the reproduction guide](../docs/REPRODUCING.md) for supported final commands.
