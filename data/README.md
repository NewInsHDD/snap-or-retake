# Dataset layout

Download the released course files separately. Photographs, generated caches and per-image predictions are not tracked.

```text
data/raw/train.csv                   original labels/metadata: 1,841 rows
data/raw/train/<image_id>.jpg        training photographs
data/raw/sample_submission.csv       test IDs and output order: 1,628 rows
data/raw/test/<image_id>.jpg         test photographs
data/work/<new_run>/                generated inputs, predictions and verification
```

Inference needs only the test photographs and sample CSV. Training also needs the complete training CSV/images. Keep the released files unchanged and pass another data directory with `--raw` if needed. Metadata determines training folds and is not an inference feature.

Treat raw data and original checkpoints as read-only. Use a fresh work directory for each run. Image-derived caches are generated from the supplied raw photographs; historical predictions or cached geometry are not required.

Save `snap-final-checkpoints.tar` as `data/work/final_delivery/snap-final-checkpoints.tar` and extract it under `models/final/` following [the README](../README.md#checkpoints). See [the reproduction guide](../docs/REPRODUCING.md) for all supported commands.
