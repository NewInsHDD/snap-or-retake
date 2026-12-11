"""Submission CSV from stored per-fold test predictions (cache path), equal mean of runs, optional flip TTA.
usage: python make_sub.py OUT.csv [--tta] RUN [RUN ...]   (cross-half members: pass both half runs)
The frozen-checkpoint raw-JPEG reproduction of the same file is predict_final.py (--tta, --members)."""
import sys, numpy as np, pandas as pd
from fast2 import RUNS
from fast import RAW
out, args = sys.argv[1], sys.argv[2:]
tta = '--tta' in args; runs = [a for a in args if a != '--tta']
sub = pd.read_csv(RAW / 'sample_submission.csv'); col = [c for c in sub.columns if c != 'image_id'][0]
P = []
for r in runs:
    for k in range(4):
        files = ['test_pred.csv'] + (['test_pred_flip.csv'] if tta else [])
        P.append(np.mean([pd.read_csv(RUNS / r / f'fold{k}' / f).set_index('image_id').pred.reindex(sub.image_id) for f in files], 0))
sub[col] = np.clip(np.mean(P, 0), 0, 1)
assert sub[col].notna().all() and len(sub) == 1628
sub.to_csv(out, index=False); print(out, len(sub), float(sub[col].mean()))
