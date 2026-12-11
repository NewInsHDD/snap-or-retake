# Final implementation provenance

The selected network, data, loss, optimizer and training implementations come from the verified original final experiments. Unused model dispatch branches and standalone historical analysis scripts have been removed; selected constructor arguments and checkpoint loading are unchanged. `source_manifest.json` lists their SHA-256 hashes. The adapter in `worker.py` replaces active filesystem paths, prepares fresh inputs and calls these original model/data/optimizer functions. `run.py` isolates each stage in an offline container. Original prediction/combination scripts remain in historical recovery archives; the supported mirror and blend policies are implemented directly in worker.py.

| Source | Original experiment | Public experiment row |
|---|---|---|
| historical/27_mobilenet1536 | MobileNetV3-Large1536 | 27 |
| historical/30_convnext1536_partial | Partially fine-tuned ConvNeXt1536 | 30 |
| historical/32_convnext1024_full | Fully fine-tuned ConvNeXt1024, LR 0.0003 | 32 |
| worker.py: predict | Original/mirror probability averaging | 36 |
| historical/automatic_rectification and Docker-fetched SAM2 | Original automatic SAM2 v1 geometry | Preprocessing for 50 |
| historical/50_rectified_dinov2 | Fully fine-tuned rectified DINOv2 ViT-B/14 | 50 |
| worker.py: blend | Exact weighted final assembly | 51 and 53 |

SAM2 upstream revision: `2b90b9f5ceec907a1c18123530e92e794ad901a4` from [facebookresearch/sam2](https://github.com/facebookresearch/sam2). DINOv2 upstream revision: `7764ea0f912e53c92e82eb78a2a1631e92725fc8` from [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2). Both are fetched from immutable source archives during Docker builds; `dependencies.json` pins archive SHA-256 and every tested source-file hash. The downloaded code stays inside `/opt/sam2` and `/opt/dinov2` in the images, with its original licenses. Copies of the Apache and embedded CLIP MIT license notices remain under `final_solution/licenses/`. Official model documentation is available in the pinned upstream repositories; the training initializer provenance manifest remains under historical/50_rectified_dinov2/licenses. Torchvision architectures/initial weights are supplied by the pinned installed dependency. The CNN data/training helpers derive from the course reference solution and the recorded project modifications.

No cloned upstream repositories or learned weight binaries are committed. The removed bundled copies and their exact provenance remain in ignored local research storage. The Docker downloader verifies archive content before extracting and checks all previously tested files. The complete offline inference and four training smoke tests passed again with the bundled copies absent.

Historical configurations can contain original absolute provenance paths. Runtime adapters replace every consumed raw/cache/output/initial-weight path with the explicit CLI mounts. No historical per-image predictions, reviewed IDs or cached document geometry are included in or needed by prediction. Work and checkpoint files belong under ignored data/work or models directories.

The repository-root course src/scripts/Docker setup has been archived and removed from the final tree. Runtime dependency-path reports from the post-cleanup smoke test verify model-local src resolution. Original root implementations are recoverable from Git history; private recovery snapshots retain working-tree changes and never-committed provenance copies.
