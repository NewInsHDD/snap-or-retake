"""Combine two cross-half pseudo-label runs (pseudo_half 0 and 1) into one honest run directory.

For every photo (fold-k validation photo or test photo) the prediction is taken from the run whose pseudo pool did NOT
contain that photo, so no prediction comes from a model that was trained on the photo (with a teacher label).
usage: python xps_combine.py OUT RUN_HALF0 RUN_HALF1
"""
import sys, json
from pathlib import Path
import pandas as pd
from fast2 import half_of, RUNS
from fast import report


def main(out, r0, r1):
    runs = {0: RUNS / r0, 1: RUNS / r1}
    for h, r in runs.items():
        assert json.load(open(r / 'config.json'))['pseudo_half'] == h, r
    o = RUNS / out
    for k in range(4):
        (o / f'fold{k}').mkdir(parents=True, exist_ok=True)
        for f in ['val_private.csv', 'test_pred.csv']:
            d = {h: pd.read_csv(r / f'fold{k}' / f) for h, r in runs.items()}
            assert d[0].image_id.equals(d[1].image_id)
            unseen_by = 1 - d[0].image_id.map(half_of)        # half-0 photos come from the half-1 run and vice versa
            res = d[0].copy(); res['pred'] = d[0].pred.where(unseen_by == 0, d[1].pred)
            res.to_csv(o / f'fold{k}' / f, index=False)
        s = [json.load(open(r / f'fold{k}' / 'summary.json')) for r in runs.values()]
        json.dump({'fold': k, 'minutes': sum(x['minutes'] for x in s), 'members': [r0, r1]},
                  open(o / f'fold{k}' / 'summary.json', 'w'), indent=1)
    cfg = json.load(open(runs[0] / 'config.json')); cfg.pop('pseudo_half')
    cfg.update(name=out, note=f'cross-half pseudo combination of {r0} + {r1} (each photo predicted by the run that never saw it)')
    json.dump(cfg, open(o / 'config.json', 'w'), indent=1)
    report(out, [0, 1, 2, 3], sys.argv[4] if len(sys.argv) > 4 else '')


if __name__ == '__main__':
    main(*sys.argv[1:4])
