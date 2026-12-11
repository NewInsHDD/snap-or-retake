"""Pooled 4-fold OOF (eval_ok rows) with and without horizontal-flip TTA (mean of plain + mirrored prediction).

usage: python tta_report.py RUN [RUN ...]      (single runs, or cross-half pairs given as A/B -> plain mean of both)
Prints per-run plain / flip-only / TTA OOF and the equal-mean ensemble of all given runs.
"""
import sys
import numpy as np, pandas as pd
from fast2 import RUNS


def oof(run, suffix):
    parts = run.split('/')
    d = []
    for k in range(4):
        ps = [pd.read_csv(RUNS / r / f'fold{k}' / f'val_private{suffix}.csv').set_index('image_id') for r in parts]
        v = ps[0].copy(); v['pred'] = np.mean([p.pred for p in ps], 0); d.append(v)
    d = pd.concat(d); d = d[d.eval_ok == 1].sort_index()
    return d


def rmse(p, y): return float(np.sqrt(np.mean((p - y) ** 2)))


def main(runs):
    P0, P1 = [], []
    for r in runs:
        a, b = oof(r, ''), oof(r, '_flip'); y = a.usability.to_numpy()
        assert a.index.equals(b.index)
        t = (a.pred + b.pred) / 2
        print(f'{r:28s} plain {rmse(a.pred, y):.6f} flip {rmse(b.pred, y):.6f} tta {rmse(t, y):.6f} '
              f'n={len(y)}', flush=True)
        P0.append(a.pred.to_numpy()); P1.append(t.to_numpy())
    if len(runs) > 1:
        print(f'equal mean: plain {rmse(np.mean(P0, 0), y):.6f} tta {rmse(np.mean(P1, 0), y):.6f}')


if __name__ == '__main__':
    main(sys.argv[1:])
