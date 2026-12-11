"""Horizontal-flip prediction for frozen fold checkpoints (prediction-time change, no training).

usage: python tta_eval.py RUN [RUN ...]
For every fold model of RUN (checkpoint SHA256 verified), predict the mirrored image of every fold-k validation photo
and every test photo, using the same letterboxed uint8 cache as training. Writes fold*/val_private_flip.csv and
fold*/test_pred_flip.csv (pred = prediction of the mirrored image only). Mirroring is the training augmentation
(p=.5), so the mirrored photo is in the training distribution. One image's prediction never depends on another
(ConvNeXt has LayerNorm only, eval mode).
"""
import sys, json
import numpy as np, pandas as pd, torch
from fast2 import pixels, RUNS
from fast import table
from predict_final import load
from src.config import autocast


MODE = 'flip'   # 'flip': mirror (x); 'rot': 180-degree rotation (x and y); 'rotflip': vertical flip (y)


@torch.inference_mode()
def predict_flip(model, cfg, a, rows, bs=8):
    out = []
    dims = {'flip': (-1,), 'rot': (-1, -2), 'rotflip': (-2,)}[MODE]
    for s in range(0, len(rows), bs):
        x = torch.from_numpy(np.ascontiguousarray(a[rows[s:s + bs]])).cuda()[:, None].float().div_(255).flip(dims)
        with autocast(torch.device('cuda'), True, cfg['precision']):
            out.append(model(x).float().sigmoid().cpu())
    return torch.cat(out).numpy().astype(np.float64)


def main(runs):
    t = table()
    for run in runs:
        prep = json.load(open(RUNS / run / 'config.json')).get('prep', '')
        tr_a, tr_i = pixels(1024, 'train', prep); te_a, te_i = pixels(1024, 'test', prep)   # rect caches ignore size
        for k in range(4):
            d = RUNS / run / f'fold{k}'
            if (d / f'test_pred_{MODE}.csv').exists():
                print('done', d, flush=True); continue
            model, cfg, _ = load(run, k)
            assert cfg['cache_size'] == 1024 and cfg.get('prep', '') == prep
            va = pd.read_csv(d / 'val_private.csv'); te = pd.read_csv(d / 'test_pred.csv')
            va['pred'] = predict_flip(model, cfg, tr_a, [tr_i[i] for i in va.image_id])
            va.to_csv(d / f'val_private_{MODE}.csv', index=False)
            te['pred'] = predict_flip(model, cfg, te_a, [te_i[i] for i in te.image_id])
            te.to_csv(d / f'test_pred_{MODE}.csv', index=False)
            del model; torch.cuda.empty_cache()
            print(run, k, MODE, 'done', flush=True)


if __name__ == '__main__':
    args = sys.argv[1:]
    if args and args[0].startswith('--mode='): MODE = args.pop(0)[7:]
    main(args)
