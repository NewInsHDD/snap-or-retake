# Supplementary research archive

This local research branch preserves selected historical implementations for the pseudo-labeling defence. It is separate from the submitted `main` solution. The root README, final_solution, configurations and EXPERIMENTS.md are unchanged from submission commit `bafa836025ce7947ea45daa979ae50dcbb3bcadf`. No archived pipeline is imported by the final solution. Do not publish this archive or push it to a public remote.

## Research questions and evidence

| Question | Preserved records | Validation scope / result |
|---|---|---|
| Can unfamiliar photographs with teacher targets help? | RTX5000 Plan52, source, control and pseudo configurations, aggregate reports and epoch curves | Fold 2 only: control 0.125440, pseudo 0.123015. Original loss divides weighted pseudo SSE by real batch size. |
| Does document diversity help at matched photograph count? | RTX5000 Plan54, original selectors/trainers and aggregate comparisons | Fold 0: 733 photographs from 25 vs 50 pages, 264 updates each: 0.133785 vs 0.126514. Full baseline 0.120401 has more images/updates. One selection seed; no four-fold claim. |
| How does pseudo-label loss weight matter? | RTX5000 Plan56, original source, recovery source, configurations and curves | Completed fold-0 weights 0.2/0.5/1.0: 0.119853/0.117032/0.117854. Separate real/pseudo means differ from Plan52. Fold 2 was interrupted; prepared folds and confidence configs are not completed results. |
| Do early gains survive a seed check? | AWS fast.py, launch scripts, per-run configs/reports/curves | Five-epoch folds 0/2: seed-42 pseudo gain failed confirmation at seed 43. |
| Does the matched Tiny/Small comparison support pseudo-labeling? | AWS fast2.py and all four matched runs | Strict four-fold labelled-only Tiny/Small 0.115989/0.114749; pseudo-labelled Tiny/Small 0.112753/0.112301. Test photographs are pseudo-training inputs. Concatenation increases optimizer updates, an additional confound. |
| Is a student imitating the teacher more strongly on seen inputs? | analysis/teacher_imitation_checks.json and original verify_evidence.py | Student-minus-teacher RMS on seen pseudo-pool test vs unseen validation: Tiny 0.014776 vs 0.027847; Small 0.014989 vs 0.030573. This is consistency evidence, not proof of causation. |
| Can cross-half training reduce exposure-related effects? | AWS xps_combine.py, hash-half selection in fast2.py, queue20–25, half-run/combined reports, TTA and teacher-iteration source | Transductive diagnostics, not ordinary strict OOF. Further Tiny teacher round, Small and ImageNet-22k-to-1k initializations are retained. |

The AWS archive contains 41 finished run records; controls and a few inexpensive related comparisons are retained to preserve their baselines. The original experiment log is contemporaneous evidence: its hypotheses, causal interpretations and historical decisions are not newly validated conclusions. The more cautious interpretation in the submitted EXPERIMENTS.md remains applicable.

## Layout and provenance

- `rtx5000/`: original Plan52/54/56 source, configurations, container definitions, aggregate results and epoch curves. Plan56 recovery source is separate. Recorded environment files are under `environment/`.
- `aws/experiments/fast/`: original runners/helpers/launch commands and 41 finished run records with configurations, aggregate reports and curves. `RUN_INDEX.csv` and `results.csv` index runs; compact fold strings can omit a leading zero, so inspect report.json fold keys for coverage.
- `analysis/`: original teacher-imitation code/results and selected aggregate records from the local evidence audit. `verify_evidence.py` is the original broader audit and references private inputs intentionally absent here.
- `provenance/FILES.json`: original export-relative paths, byte counts and SHA-256 for byte-for-byte copies. Other provenance files record source revision checks and limitations.

Sources came from the local 2026-12-11 RTX5000 evidence export and extracted AWS `snap_or_retake_finished_experiments_20261209_1923` archive. No new external sources were fetched. Course/model attribution remains in the submitted provenance and experiment records. Original source was not rewritten.

## Validation distinctions

Ordinary AWS four-fold supervised/pseudo runs retain official group_strict outer validation: teachers and supervised training exclude the scored fold's labels, and its photographs are not added to these ordinary students' pools. Pseudo-training on competition test images is transductive exposure even when the validation photographs remain held out.

Cross-half runs add outer-validation photographs to a pseudo-pool and partition it by an image-ID hash. A half model's raw validation report includes photographs it saw with pseudo targets; that report is contaminated and is not strict OOF. xps_combine.py routes each diagnostic prediction through the opposite half. The routed, half-mean and flip-TTA metrics still belong to transductive research and must not be relabeled as ordinary strict OOF. Historical ID routing is retained for analysis only; it is not the final submission's image-only prediction policy. The archive contains no per-image routing lists or predictions.

## Original environments and reproduction limits

RTX5000: NVIDIA RTX 5000 Ada, Linux Docker `dl2026-student:latest`, Python 3.11.9, torch 2.4.1+cu124, torchvision 0.19.1+cu124, NumPy 1.26.4 and pandas 2.2.3. Compose paths/driver mounts are machine-specific historical records.

AWS: NVIDIA L4, Python 3.10.20, torch 2.10.0+cu128, torchvision 0.25.0+cu128, NumPy 2.2.6 and pandas 2.3.3; FP16, GPU-cached preprocessing/augmentation and optional compilation. These differences limit comparisons with older runs. Original absolute paths and queue waits remain unchanged.

Exact earlier AWS revisions were not separately saved. The available archive-time combined fast2 hash is `f7af6d57d69f8e15`, independently verified against the original archive description; recorded older run hashes differ. Similar defaults do not prove equivalence. All RTX source hashes match their exported manifests. Plan56's separately preserved finalization recovery changed numerical reload checks without claiming a new trained result.

Restricted datasets/selections, per-image predictions, OCR outputs, features, weights and caches are absent. Reruns require authorized original inputs/artifacts and restored paths/environments. No historical training or exact replay was certified here. Empty original helpers and prepared-but-unrun configs remain as evidence. No common execution framework was added.
