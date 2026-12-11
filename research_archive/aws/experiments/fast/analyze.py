"""CPU-only analysis: per-run pooled RMSE, ensembles, per-family/size/usability error breakdown."""
import sys, itertools
from pathlib import Path
import numpy as np, pandas as pd

RUNS = Path(__file__).parent / 'runs'


def load(name, ema=False):
    f = 'val_private_ema.csv' if ema else 'val_private.csv'
    parts = [pd.read_csv(p) for p in sorted((RUNS / name).glob(f'fold*/{f}'))]
    if len(parts) < 2:
        return None
    d = pd.concat(parts); d = d[d.eval_ok == 1].set_index('image_id').sort_index()
    return d


def rmse(e):
    return float(np.sqrt(np.mean(np.square(e))))


def main(groups):
    runs = {r.name: load(r.name) for r in sorted(RUNS.iterdir()) if r.is_dir()}
    runs = {k: v for k, v in runs.items() if v is not None}
    for k, v in runs.items():
        print(f'{k:16s} pooled {rmse(v.pred - v.usability):.5f}')
    for g in groups:
        names = g.split('+')
        p = np.mean([runs[n].pred for n in names], 0)
        y = runs[names[0]].usability
        print(f'ENS {g:40s} {rmse(p - y):.5f}')
    if groups:
        names = groups[-1].split('+')
        d = runs[names[0]].copy(); d['pred'] = np.mean([runs[n].pred for n in names], 0)
        d['err'] = d.pred - d.usability
        d['ubin'] = pd.cut(d.usability, [0, .2, .4, .6, .8, 1.01])
        d['sbin'] = pd.cut(d.size_pt, [0, 8, 10, 12, 100])
        for col in ['fold', 'family', 'ubin', 'sbin']:
            t = d.groupby(col, observed=True).err.agg(n='size', bias='mean', rmse=lambda e: rmse(e))
            t['sse_share'] = d.groupby(col, observed=True).err.apply(lambda e: np.sum(e ** 2)) / np.sum(d.err ** 2)
            print(t.round(4))
        print('worst 15:'); print(d.reindex(d.err.abs().sort_values(ascending=False).index)
                                   [['fold', 'family', 'size_pt', 'usability', 'pred', 'err']].head(15).round(3))


if __name__ == '__main__':
    main(sys.argv[1:])
