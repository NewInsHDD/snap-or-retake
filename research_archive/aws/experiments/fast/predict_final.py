"""Reproduce the final submission from the frozen checkpoints only (offline, one image in -> one prediction out).

usage: python predict_final.py OUT.csv [--check-oof]
  For each of the 4 members x 4 fold checkpoints: verify the checkpoint SHA256 recorded at training time,
  then predict every test photo from its raw JPEG with the training-time preprocessing
  (src.data.resize_photo -> src.data.letterbox, grey, 1024). Each photo is processed on its own
  (batch size 1), so no prediction depends on another test image.
  Member prediction = mean of its 4 fold models; final = equal mean of the 4 members, clipped to [0, 1].
  --tta: each photo is predicted together with its horizontal mirror (2-image batch of the SAME photo), mean taken.
  Cross-half pseudo runs are passed as their two half runs (e.g. xh12a_s42 xh12b_s42): equal mean of both = plain mean.
  --check-oof also re-predicts each fold model's held-out training photos and reports the pooled OOF RMSE.
No network access is needed: backbone code comes from torchvision, weights from final.pt.
"""
import argparse, hashlib, json, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd, torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from src.data import resize_photo, letterbox
from src.config import autocast
from fast import RAW, RUNS, build, table
import torchvision.models as tvm

MEMBERS = ['h12_s42', 'cnxs12_s42', 'h12plTS_s42', 'cnxs12plTS_s42']


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load(member, fold):
    d = RUNS / member / f'fold{fold}'
    want = json.load(open(d / 'summary.json'))['checkpoint_sha256']
    got = sha256(d / 'final.pt')
    assert got == want, f'{member} fold{fold}: checkpoint hash mismatch'
    ck = torch.load(d / 'final.pt', map_location='cpu', weights_only=False)
    cfg = ck['cfg']
    assert cfg == json.load(open(RUNS / member / 'config.json')), 'checkpoint cfg != run config'
    real_get = tvm.get_model                     # build the architecture without pretrained weights:
    tvm.get_model = lambda arch, weights=None: real_get(arch, weights=None)   # all weights come from final.pt
    try:
        if cfg.get('arch', '').startswith('dinov2'):   # architecture from the local hub code; weights from final.pt
            from models import DinoNet
            torch.hub.set_dir(str(HERE.parent.parent / 'cache/torch/hub'))
            m = DinoNet(cfg['arch'], .5, cfg['micro_batch_size'], cfg['dino_size'], cfg.get('drop_path', 0.))
        else:
            m = build(cfg, .5)
    finally:
        tvm.get_model = real_get
    m.load_state_dict(ck['model'], strict=True)
    return m.cuda().eval(), cfg, got


def photo(split, image_id, tmp):
    dst = tmp / f'{image_id}.jpg'
    resize_photo(RAW / split / f'{image_id}.jpg', dst, 1024)
    x = letterbox(dst, 1024); dst.unlink()
    return x


@torch.no_grad()
def predict(model, cfg, xs, tta=False):
    out = []
    for x in xs:   # one image at a time
        t = torch.from_numpy(x)[None, None].cuda().float().div_(255)
        if tta:    # the photo and its mirror image (training augmentation), averaged: still one photo in
            t = torch.cat([t, t.flip(-1)])
        with autocast(torch.device('cuda'), True, cfg['precision']):
            out.append(float(model(t).float().sigmoid().mean()))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--check-oof', action='store_true')
    ap.add_argument('--members', nargs='+', default=MEMBERS, help='run names; equal mean of their fold models')
    ap.add_argument('--tta', action='store_true', help='average each photo with its horizontal mirror')
    a = ap.parse_args()
    members = a.members
    tmp = Path(tempfile.mkdtemp())
    test_ids = pd.read_csv(RAW / 'sample_submission.csv').image_id.tolist()
    xt = [photo('test', i, tmp) for i in test_ids]
    t = table() if a.check_oof else None
    member_test, oof, hashes = {}, {}, {}
    for m in members:
        folds = []
        for f in range(4):
            model, cfg, h = load(m, f); hashes[f'{m}/fold{f}'] = h
            folds.append(predict(model, cfg, xt, a.tta))
            if a.check_oof:
                va = t[(t.fold == f) & (t.eval_ok == 1)]
                p = predict(model, cfg, [photo('train', i, tmp) for i in va.image_id], a.tta)
                oof.setdefault(m, []).append(pd.DataFrame({'image_id': va.image_id, 'y': va.usability, 'p': p}))
            del model; torch.cuda.empty_cache()
            print(m, f, 'done', flush=True)
        member_test[m] = np.mean(folds, 0)
    final = np.clip(np.mean([member_test[m] for m in members], 0), 0, 1)
    sub = pd.read_csv(RAW / 'sample_submission.csv')
    col = [c for c in sub.columns if c != 'image_id'][0]
    sub[col] = pd.Series(final, index=test_ids).reindex(sub.image_id).to_numpy()
    sub.to_csv(a.out, index=False)
    rep = {'checkpoints_verified': len(hashes), 'members': members, 'tta': a.tta}
    if a.check_oof:
        d = [pd.concat(oof[m]).set_index('image_id').sort_index() for m in members]
        y = d[0].y.to_numpy(); P = np.column_stack([x.p.to_numpy() for x in d])
        rep.update(n=len(y), member_oof={m: float(np.sqrt(np.mean((P[:, i] - y) ** 2))) for i, m in enumerate(members)},
                   ensemble_oof=float(np.sqrt(np.mean((P.mean(1) - y) ** 2))))
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
