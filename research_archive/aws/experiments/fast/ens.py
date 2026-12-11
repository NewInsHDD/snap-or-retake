"""CPU-only ensemble evaluation + local submission file (never submitted automatically).

usage: python ens.py OUT_NAME member1 member2 ...
  * equal-weight mean of members: pooled 4-fold OOF on eval_ok=1 (1794 rows);
  * honest weighted variant: for each fold k, non-negative weights summing to 1 are fitted on the OOF rows of the
    other three folds only and applied to fold k (nested, so the reported pooled RMSE is not fitted on its own rows);
  * test prediction of a member = mean of its four fold models' test_pred.csv; the ensemble uses the equal mean.
Writes submissions/<OUT_NAME>.csv and submissions/<OUT_NAME>.json (aggregate metrics only).
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import nnls

HERE = Path(__file__).resolve().parent
RUNS = HERE / 'runs'


def oof(name):
    d = pd.concat([pd.read_csv(RUNS / name / f'fold{f}' / 'val_private.csv') for f in range(4)])
    return d[d.eval_ok == 1].set_index('image_id').sort_index()


def test(name):
    return pd.concat([pd.read_csv(RUNS / name / f'fold{f}' / 'test_pred.csv').set_index('image_id').pred
                      for f in range(4)], axis=1).mean(1)


def rmse(e):
    return float(np.sqrt(np.mean(np.square(e))))


def simplex_weights(P, y):
    # NNLS with a heavily weighted sum-to-one row
    A = np.vstack([P, 1e3 * np.ones(P.shape[1])]); b = np.append(y, 1e3)
    w, _ = nnls(A, b); return w / w.sum()


def main(out, members):
    o = [oof(m) for m in members]
    base = o[0]
    assert len(base) == 1794 and all(x.index.equals(base.index) for x in o)
    y = base.usability.to_numpy(); fold = base.fold.to_numpy()
    P = np.column_stack([x.pred.to_numpy() for x in o])
    eq = P.mean(1)
    rep = {'members': members, 'n': len(y),
           'member_rmse': {m: rmse(P[:, i] - y) for i, m in enumerate(members)},
           'equal_rmse': rmse(eq - y),
           'equal_fold_rmse': {int(k): rmse(eq[fold == k] - y[fold == k]) for k in range(4)}}
    nested = np.empty_like(y); weights = {}
    for k in range(4):
        w = simplex_weights(P[fold != k], y[fold != k]); weights[k] = dict(zip(members, np.round(w, 3).tolist()))
        nested[fold == k] = P[fold == k] @ w
    rep['nested_weighted_rmse'] = rmse(nested - y); rep['nested_weights_per_heldout_fold'] = weights
    T = pd.concat([test(m) for m in members], axis=1)
    sub = pd.read_csv(RUNS.parent.parent.parent / 'cache/raw_links/9ce39b81ef0b1e47/sample_submission.csv')
    col = [c for c in sub.columns if c != 'image_id'][0]
    sub[col] = T.mean(1).reindex(sub.image_id).to_numpy().clip(0, 1)
    assert sub[col].notna().all()
    d = HERE / 'submissions'; d.mkdir(exist_ok=True)
    sub.to_csv(d / f'{out}.csv', index=False)
    json.dump(rep, open(d / f'{out}.json', 'w'), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
