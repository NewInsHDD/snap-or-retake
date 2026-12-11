"""Faster strict-fold runner (same model, folds, optimizer groups, loss scaling, schedule as fast.py).

Engineering changes vs fast.py (no change to the model maths):
  * letterboxed grey uint8 pixels computed ONCE per cache size (same src.data.letterbox) and stored as
    a .npy memmap; training images live on the GPU as uint8, flip/shift augmentation runs on the GPU
    (no JPEG decode / resize per epoch, no DataLoader workers -> ~1 CPU core used);
  * micro-batch 8 (encoder micro-batch 8) instead of 2: ConvNeXt has only LayerNorm, so per-sample
    maths is unchanged; loss is still the sum over the effective batch of 32 divided by 32;
  * the training loss is accumulated on the GPU (one host sync per epoch, not per micro-batch);
  * validation / test inference with batch 16;
  * torch.compile of the training forward (measured on L4: 1.57 -> 1.36 s per 32-image step; the GPU is
    memory-bandwidth bound, so micro-batch 8 alone is not faster than 2, and eager bf16 is not faster);
  * per-fold test predictions are saved (test_pred.csv) for ensembles and fold-safe pseudo-labels.
Augmentation RNG is a seeded torch CPU generator (flip p=.5, shift up to max_shift px with grey pad),
so seeds are not bit-identical to fast.py runs; compare against fast2 controls.
Stop flag: create experiments/fast/STOP to stop at the next epoch boundary.
"""
import argparse, hashlib, json, math, os, sys, time, gc
from pathlib import Path
import numpy as np, pandas as pd, torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from src.config import seed_everything, autocast
from src.data import letterbox, GREY
from src.optim import param_groups, lr_at
from models import Net, TVNet, DinoNet, dino_groups
from fast import (PROJECT, RAW, CACHES, WEIGHTS, RUNS, STOP, sha_file, atomic, table, paths, build, llrd_groups,
                  report)

PIX = PROJECT / 'cache/letterbox_u8'


def source_hash():
    h = hashlib.sha256()
    for p in sorted([HERE / 'fast.py', HERE / 'fast2.py', HERE / 'models.py', HERE / 'crop.py', *(HERE / 'src').glob('*.py')]):
        h.update(p.name.encode()); h.update(p.read_bytes())
    return h.hexdigest()[:16]


def pixels(size, split, prep=''):
    """(N, size, size) uint8 memmap of letterboxed grey photos + id list, built once from the resize cache.
    prep='crop': page crop from the full-resolution JPEG (crop.crop_letterbox), same letterbox otherwise."""
    if prep.startswith('rect:'):   # rectified-page cache built by experiments/rect/rectify.py (size argument unused)
        root = PROJECT / 'cache/rect'; name = prep[5:]
        ids = json.load(open(root / f'{name}_{split}_ids.json'))
        return np.load(root / f'{name}_{split}.npy', mmap_mode='r'), {k: i for i, k in enumerate(ids)}
    PIX.mkdir(parents=True, exist_ok=True)
    tag = f'_{prep}' if prep else ''
    f, fi = PIX / f'{split}_{size}{tag}.npy', PIX / f'{split}_{size}{tag}_ids.json'
    if not f.exists():
        ids = (pd.read_csv(RAW / 'train.csv').image_id if split == 'train'
               else pd.read_csv(RAW / 'sample_submission.csv').image_id).tolist()
        cfg = {'cache_size': size}
        tmp = Path(str(f) + '.tmp.npy')
        a = np.lib.format.open_memmap(tmp, 'w+', np.uint8, (len(ids), size, size))
        if prep == 'crop':
            from crop import crop_letterbox
            for i, k in enumerate(ids):
                a[i] = crop_letterbox(RAW / split / f'{k}.jpg', size)
        else:
            for i, p in enumerate(paths(cfg, ids, split)):
                a[i] = letterbox(p, size)
        a.flush(); del a; os.replace(tmp, f); json.dump(ids, open(fi, 'w'))
    ids = json.load(open(fi))
    return np.load(f, mmap_mode='r'), {k: i for i, k in enumerate(ids)}


def take(size, split, image_ids, prep=''):
    a, index = pixels(size, split, prep)
    return torch.from_numpy(np.ascontiguousarray(a[[index[i] for i in image_ids]]))


def augment(xb, gen, shift, rot180=False):
    """xb uint8 (B,H,W) on GPU -> float (B,1,H,W) in [0,1]; mirror p=.5, shift up to `shift` px (grey pad);
    rot180: additionally rotate by 180 degrees with p=.5 (rectified pages: the label belongs to the upright page)."""
    b, h, w = xb.shape
    flip = torch.rand(b, generator=gen) < .5
    d = torch.randint(0, 2 * shift + 1, (b, 2), generator=gen)
    rot = (torch.rand(b, generator=gen) < .5) if rot180 else torch.zeros(b, dtype=torch.bool)
    pad = torch.nn.functional.pad(xb, (shift, shift, shift, shift), value=GREY)
    out = torch.empty_like(xb)
    for i in range(b):
        v = pad[i, d[i, 0]:d[i, 0] + h, d[i, 1]:d[i, 1] + w]
        v = v.flip(1) if flip[i] else v
        out[i] = v.flip(0, 1) if rot[i] else v
    return out[:, None].float().div_(255)


@torch.inference_mode()
def predict(model, x_u8, cfg, bs=16):
    model.eval(); out = []
    for s in range(0, len(x_u8), bs):
        x = x_u8[s:s + bs].cuda(non_blocking=True)[:, None].float().div_(255)
        with autocast(torch.device('cuda'), True, cfg['precision']):
            out.append(model(x).float().sigmoid().cpu())
    return torch.cat(out).numpy().astype(np.float64)


def update(model, opt, scaler, cfg, x, y, w):
    opt.zero_grad(set_to_none=True); total = torch.zeros((), device='cuda')
    mb = cfg['micro_batch_size']
    for s in range(0, len(x), mb):
        with autocast(torch.device('cuda'), True, cfg['precision']):
            out = model(x[s:s + mb])
        se = (w[s:s + mb] * (out.float().sigmoid() - y[s:s + mb]) ** 2).sum() / len(x)
        if cfg.get('loss') == 'bce':    # soft-label binary cross-entropy on the logit (target in [0, 1])
            loss = (w[s:s + mb] * torch.nn.functional.binary_cross_entropy_with_logits(
                out.float(), y[s:s + mb], reduction='none')).sum() / len(x)
        else:
            loss = se
        scaler.scale(loss).backward(); total += se.detach()
    scaler.unscale_(opt); norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    old = scaler.get_scale(); scaler.step(opt); scaler.update()
    skipped = scaler.get_scale() < old
    if not skipped and not torch.isfinite(norm): raise RuntimeError('non-finite grad without skip')
    return total, skipped


def teacher_test(cfg, fold):
    """Fold-k test predictions of the teacher run(s) (fold-safe: none saw fold-k labels); mean over teachers."""
    preds = []
    for name in cfg['pseudo'].split('+'):
        f = RUNS / name / f'fold{fold}' / 'test_pred.csv'
        assert f.exists(), f
        preds.append(pd.read_csv(f).set_index('image_id').pred)
    return pd.concat(preds, axis=1).mean(1).rename('pred').reset_index()


def half_of(image_id):
    """Fixed, seed-free split of unlabelled photos into two halves (sha256 of the id)."""
    return int(hashlib.sha256(image_id.encode()).hexdigest(), 16) % 2


def teacher_val(cfg, fold):
    """Fold-k OOF predictions of the teacher run(s) on fold-k photos (teachers never saw fold-k labels)."""
    preds = [pd.read_csv(RUNS / n / f'fold{fold}' / 'val_private.csv').set_index('image_id').pred
             for n in cfg['pseudo'].split('+')]
    return pd.concat(preds, axis=1).mean(1).rename('pred').reset_index()


def train_fold(cfg, t, fold, out, test_ids):
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'val_private.csv').exists():
        print('already complete', out, flush=True); return
    tr = t[t.fold != fold].reset_index(drop=True); va = t[t.fold == fold].reset_index(drop=True)
    ok = va.eval_ok.to_numpy() == 1
    size = cfg['cache_size']
    prep = cfg.get('prep', '')
    xs = [take(size, 'train', tr.image_id, prep)]; ys = [tr.usability.to_numpy(np.float32)]; ws = [np.ones(len(tr), np.float32)]
    if cfg.get('pseudo'):
        ps = teacher_test(cfg, fold)
        if 'pseudo_half' in cfg:   # cross-half: pool = test + fold-k val photos (teacher labels), keep one half only
            ps = ps[ps.image_id.map(half_of) == cfg['pseudo_half']]
            pv = teacher_val(cfg, fold); pv = pv[pv.image_id.map(half_of) == cfg['pseudo_half']]
            xs.append(take(size, 'train', pv.image_id, prep)); ys.append(pv.pred.to_numpy(np.float32))
            ws.append(np.full(len(pv), cfg['pseudo_weight'], np.float32))
        xs.append(take(size, 'test', ps.image_id, prep)); ys.append(ps.pred.to_numpy(np.float32))
        ws.append(np.full(len(ps), cfg['pseudo_weight'], np.float32))
    x_tr = torch.cat(xs).cuda(); y_tr = torch.from_numpy(np.concatenate(ys)).cuda()
    w_tr = torch.from_numpy(np.concatenate(ws)).cuda(); del xs
    x_va = take(size, 'train', va.image_id, prep).pin_memory()
    seed_everything(cfg['seed'])
    if cfg.get('arch', '').startswith('dinov2'):
        torch.hub.set_dir(str(PROJECT / 'cache/torch/hub'))
        model = DinoNet(cfg['arch'], float(tr.usability.mean()), cfg['micro_batch_size'], cfg['dino_size'],
                        cfg.get('drop_path', 0.)).cuda()
        groups = dino_groups(model, cfg['weight_decay'], cfg['head_lr'], cfg['lr'], cfg['llrd'])
    else:
        model = build(cfg, float(tr.usability.mean())).cuda()
        model.micro_batch = cfg['micro_batch_size']
        groups = param_groups(model, cfg['weight_decay'], base_lr=cfg['lr'])
        if cfg.get('llrd'):
            groups = llrd_groups(model, cfg['weight_decay'], cfg['lr'], cfg['llrd'])
    opt = torch.optim.AdamW(groups, lr=cfg['lr'])
    fwd = torch.compile(model) if cfg.get('compile') else model   # same parameters; eager model used for prediction
    n = len(x_tr); bs = cfg['batch_size']; steps = n // bs; total = cfg['epochs'] * steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_at(s, total, cfg['warmup']))
    scaler = torch.amp.GradScaler('cuda', enabled=cfg['precision'] == 'fp16')
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    curves, start = [], 1
    resume = out / 'resume.pt'
    if resume.exists():
        s = torch.load(resume, map_location='cpu', weights_only=False)
        assert s['cfg'] == cfg
        model.load_state_dict(s['model']); opt.load_state_dict(s['opt']); sched.load_state_dict(s['sched'])
        scaler.load_state_dict(s['scaler']); curves = s['curves']; start = s['epoch'] + 1
        print(f'resume fold{fold} at epoch {start}', flush=True)
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(start, cfg['epochs'] + 1):
        if STOP.exists(): raise SystemExit(f'STOP flag present; paused before fold{fold} epoch {epoch}')
        seed_everything(cfg['seed'] + 1009 * epoch); model.train(); tick = time.monotonic()
        gen = torch.Generator().manual_seed(cfg['seed'] + 1009 * epoch)
        perm = torch.randperm(n, generator=gen)
        mse = torch.zeros((), device='cuda'); retries = 0
        for step in range(steps):
            idx = perm[step * bs:(step + 1) * bs].cuda()
            x = augment(x_tr[idx], gen, cfg['max_shift'], cfg.get('rot180', False)); y = y_tr[idx]; w = w_tr[idx]
            for _ in range(6):
                v, skipped = update(fwd, opt, scaler, cfg, x, y, w); retries += int(skipped)
                if not skipped: break
            if skipped: raise RuntimeError('6 AMP overflows on one batch')
            sched.step(); mse += v
        mse = float(mse)
        if not math.isfinite(mse): raise RuntimeError('non-finite loss')
        p = predict(model, x_va, cfg)
        row = {'epoch': epoch, 'train_step_rmse': math.sqrt(mse / steps),
               'val_rmse': float(np.sqrt(np.mean((p[ok] - va.usability.to_numpy()[ok]) ** 2))),
               'lr_end': sched.get_last_lr()[0], 'amp_retries': retries, 'seconds': time.monotonic() - tick,
               'peak_gib': torch.cuda.max_memory_allocated() / 2 ** 30}
        curves.append(row); print(f'{cfg["name"]} fold{fold}', json.dumps(row), flush=True)
        atomic(out / 'epochs.csv', lambda f: pd.DataFrame(curves).to_csv(f, index=False))
        if epoch < cfg['epochs'] and cfg.get('resume_ckpt', True):
            atomic(resume, lambda f: torch.save({'cfg': cfg, 'epoch': epoch, 'model': model.state_dict(), 'opt': opt.state_dict(),
                                                 'sched': sched.state_dict(), 'scaler': scaler.state_dict(), 'curves': curves}, f))
    del x_tr, y_tr, w_tr; torch.cuda.empty_cache()
    # fixed policy: last epoch
    atomic(out / 'final.pt', lambda f: torch.save({'cfg': cfg, 'fold': fold, 'model': model.state_dict()}, f))
    te = pd.DataFrame({'image_id': test_ids})
    te['pred'] = predict(model, take(size, 'test', test_ids, prep), cfg)
    atomic(out / 'test_pred.csv', lambda f: te.to_csv(f, index=False))
    rows = va[['image_id', 'fold', 'eval_ok', 'family', 'usability', 'size_pt']].copy(); rows['pred'] = p
    atomic(out / 'val_private.csv', lambda f: rows.to_csv(f, index=False))
    json.dump({'fold': fold, 'val_rmse': curves[-1]['val_rmse'], 'trainable_params': trainable,
               'optimizer_lrs': sorted({g['initial_lr'] for g in opt.param_groups}),
               'checkpoint_sha256': sha_file(out / 'final.pt'), 'amp_retries_total': sum(c['amp_retries'] for c in curves),
               'minutes': sum(c['seconds'] for c in curves) / 60}, open(out / 'summary.json', 'w'), indent=1)
    resume.unlink(missing_ok=True)
    del model, opt; gc.collect(); torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True); ap.add_argument('--note', required=True)
    ap.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2, 3]); ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--head', default='meanmax'); ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--seed', type=int, default=42); ap.add_argument('--size', type=int, default=1024)
    ap.add_argument('--channels-last', action='store_true'); ap.add_argument('--base', default='')
    ap.add_argument('--micro-batch', type=int, default=8); ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--drop-path', type=float, default=0.); ap.add_argument('--llrd', type=float, default=0.)
    ap.add_argument('--arch', default='convnext_tiny'); ap.add_argument('--precision', default='fp16')
    ap.add_argument('--no-compile', action='store_true')
    ap.add_argument('--prep', default='', help="'crop': page crop preprocessing (crop.py)")
    ap.add_argument('--weights', default='', help='ConvNeXt-T init weights (torchvision keys), path relative to PROJECT')
    ap.add_argument('--pseudo', default=''); ap.add_argument('--pseudo-weight', type=float, default=.5)
    ap.add_argument('--pseudo-half', type=int, default=-1, help='0/1: cross-half pseudo pool (test + fold-k val), one half')
    ap.add_argument('--loss', default='mse', help="'mse' (default) or 'bce' (soft-label BCE on the logit)")
    ap.add_argument('--wd', type=float, default=.01)
    ap.add_argument('--rot180', action='store_true', help='also rotate by 180 deg with p=.5 (rectified pages)')
    ap.add_argument('--head-lr', type=float, default=0., help='DINOv2: head LR (blocks use --lr with --llrd decay)')
    ap.add_argument('--dino-size', type=int, nargs=2, default=[742, 1050], help='DINOv2 input W H (multiples of 14)')
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = True
    cfg = {'name': a.name, 'note': a.note, 'epochs': a.epochs, 'head': a.head, 'lr': a.lr, 'seed': a.seed,
           'cache_size': a.size, 'image_size': a.size, 'channels_last': a.channels_last, 'batch_size': a.batch,
           'micro_batch_size': a.micro_batch, 'weight_decay': a.wd, 'warmup': .1, 'max_shift': 16, 'precision': a.precision,
           'runner': 'fast2', 'source_hash': source_hash(), 'weights_sha256_prefix': '983f1562',
           'torch': torch.__version__}
    cfg['compile'] = not a.no_compile
    if a.drop_path: cfg['drop_path'] = a.drop_path
    if a.loss != 'mse': cfg['loss'] = a.loss
    if a.rot180: cfg['rot180'] = True
    if a.arch.startswith('dinov2'):
        cfg.update(head_lr=a.head_lr, dino_size=a.dino_size, weights_sha256_prefix='dinov2_hub')
    if a.llrd: cfg['llrd'] = a.llrd
    if a.arch != 'convnext_tiny': cfg['arch'] = a.arch
    if a.prep: cfg['prep'] = a.prep
    if a.prep.startswith('rect:'):
        cfg['rect_corners_sha256_prefix'] = {s: sha_file(PROJECT / f'cache/rect/{a.prep[5:]}_{s}_corners.json')[:12]
                                             for s in ('train', 'test')}
    if a.weights: cfg.update(weights=a.weights, weights_sha256_prefix=sha_file(PROJECT / a.weights)[:8])
    if a.pseudo:
        cfg.update(pseudo=a.pseudo, pseudo_weight=a.pseudo_weight)
        if a.pseudo_half >= 0: cfg['pseudo_half'] = a.pseudo_half
    run = RUNS / a.name; run.mkdir(parents=True, exist_ok=True)
    if (run / 'config.json').exists():
        old = json.load(open(run / 'config.json'))
        assert {k: v for k, v in old.items() if k != 'source_hash'} == {k: v for k, v in cfg.items() if k != 'source_hash'}, 'config changed; new --name'
        cfg['source_hash'] = old['source_hash']
    json.dump(cfg, open(run / 'config.json', 'w'), indent=1)
    t = table()
    test_ids = pd.read_csv(RAW / 'sample_submission.csv').image_id.tolist()
    for f in a.folds:
        train_fold(cfg, t, f, run / f'fold{f}', test_ids)
    report(a.name, a.folds, a.base)


if __name__ == '__main__':
    main()
