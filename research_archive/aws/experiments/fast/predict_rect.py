"""Reproduce a submission from frozen checkpoints and raw JPEGs only (offline; one photo in -> one prediction out).

usage: python predict_rect.py OUT.csv --members RUN [RUN ...] [--tta] [--check-oof] [--limit N]
For each photo, on its own:
  letterbox members (no 'prep' in cfg): src.data.resize_photo -> src.data.letterbox (grey 1024), as predict_final.py;
  rectified members (cfg prep 'rect:TAG'): detector canvas of the raw JPEG -> the 4 frozen fold corner detectors of
    that TAG's detector round -> best plausible quad per detector -> consensus quad -> perspective warp of the raw JPEG
    to the 1024x1448 page (experiments/rect/rectify.py functions, identical to the cache build).
  Each member = equal mean of all its fold checkpoints (cross-half members: both half runs, all 8 models);
  final = equal mean of members, clipped to [0, 1]. --tta: mean of the photo and its mirror (same photo).
Every checkpoint's SHA256 is verified against its summary.json. No network: weights come from local files.
--check-oof: training photos of fold k through fold-k models (rect: the photo's own-fold detector, as in the cache).
"""
import argparse, json, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd, torch, cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'rect'))
from predict_final import load, photo
from src.config import autocast
from fast import RAW, RUNS, table
import detector as D
import rectify as RF

DETDIR = {'r1': HERE.parent / 'rect/runs/round1', 'r2': HERE.parent / 'rect/runs/round2'}


def detectors(tag):
    ms = []
    for k in range(4):
        m = D.Det().cuda().to(memory_format=torch.channels_last)
        sd = torch.load(DETDIR[tag] / f'det_{k}' / 'model.pt', map_location='cuda', weights_only=False)['model']
        m.load_state_dict(sd); m.eval(); ms.append(m)
    return ms


def rect_photo(split, image_id, dets, fold=None):
    """raw JPEG -> rectified page (H, W) uint8; fold=None: consensus of all detectors (test), else detector `fold`."""
    path = RAW / split / f'{image_id}.jpg'
    c, (scale, ox, oy, h, w) = D.canvas(path)
    meta = {'scale': scale, 'ox': ox, 'oy': oy, 'h': h, 'w': w}
    x = torch.from_numpy(c[None].copy())
    qs = []
    for k, m in enumerate(dets):
        if fold is not None and k != fold: continue
        p, v = D.predict(m, x, k=6)
        q = D.select(p[0], v[0], .04 * h * w * scale ** 2)
        qs.append(None if q is None else D.from_canvas(q, meta))
    q = RF.mean_quad(qs) if fold is None else (None if qs[0] is None else qs[0])
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    q = None if q is None else D.order(np.float32(q))
    return RF.warp_page(g, q) if RF.valid_quad(q, *g.shape) else RF.letterbox_wh(g)


@torch.no_grad()
def predict(model, cfg, xs, tta):
    out = []
    for x in xs:
        t = torch.from_numpy(np.ascontiguousarray(x))[None, None].cuda().float().div_(255)
        if tta: t = torch.cat([t, t.flip(-1)])
        with autocast(torch.device('cuda'), True, cfg['precision']):
            out.append(float(model(t).float().sigmoid().mean()))
    return np.array(out)


def member_runs(name):
    """a member is a run name or 'A+B' for the two half runs of a cross-half member."""
    return name.split('+')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--members', nargs='+', required=True)
    ap.add_argument('--tta', action='store_true'); ap.add_argument('--check-oof', action='store_true')
    ap.add_argument('--limit', type=int, default=0, help='only the first N test photos (equivalence spot check)')
    a = ap.parse_args()
    test_ids = pd.read_csv(RAW / 'sample_submission.csv').image_id.tolist()
    if a.limit: test_ids = test_ids[:a.limit]
    preps = sorted({json.load(open(RUNS / r / 'config.json')).get('prep', '') for m in a.members for r in member_runs(m)})
    tmp = Path(tempfile.mkdtemp())
    xt = {}
    for prep in preps:
        if prep == '': xt[prep] = [photo('test', i, tmp) for i in test_ids]
        else:
            dets = detectors(prep[5:]); xt[prep] = [rect_photo('test', i, dets) for i in test_ids]; del dets
        print('test photos prepared', prep or 'letterbox', flush=True)
    t = table() if a.check_oof else None
    res, oof = {}, {}
    for mem in a.members:
        P = []
        for r in member_runs(mem):
            prep = json.load(open(RUNS / r / 'config.json')).get('prep', '')
            for f in range(4):
                model, cfg, _ = load(r, f)
                assert cfg.get('prep', '') == prep
                P.append(predict(model, cfg, xt[prep], a.tta))
                if a.check_oof:
                    va = t[(t.fold == f) & (t.eval_ok == 1)]
                    if prep == '': xs = [photo('train', i, tmp) for i in va.image_id]
                    else:
                        dets = detectors(prep[5:]); xs = [rect_photo('train', i, dets, fold=f) for i in va.image_id]; del dets
                    oof.setdefault(mem, {}).setdefault(r, []).append(pd.Series(predict(model, cfg, xs, a.tta), index=va.image_id))
                del model; torch.cuda.empty_cache()
                print(mem, r, f, 'done', flush=True)
        res[mem] = np.mean(P, 0)
    final = np.clip(np.mean([res[m] for m in a.members], 0), 0, 1)
    sub = pd.read_csv(RAW / 'sample_submission.csv')
    col = [c for c in sub.columns if c != 'image_id'][0]
    if a.limit: sub = sub[sub.image_id.isin(test_ids)].copy()
    sub[col] = pd.Series(final, index=test_ids).reindex(sub.image_id).to_numpy()
    sub.to_csv(a.out, index=False)
    rep = {'members': a.members, 'tta': a.tta, 'n_test': len(test_ids)}
    if a.check_oof:
        tt = t[t.eval_ok == 1].set_index('image_id').sort_index()
        per = {}
        for mem, runs in oof.items():
            per[mem] = pd.concat([pd.concat(v).sort_index() for v in runs.values()], axis=1).mean(1).reindex(tt.index)
        y = tt.usability.to_numpy()
        rep['member_oof'] = {m: float(np.sqrt(np.mean((p.to_numpy() - y) ** 2))) for m, p in per.items()}
        rep['ensemble_oof'] = float(np.sqrt(np.mean((np.mean([p.to_numpy() for p in per.values()], 0) - y) ** 2)))
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
