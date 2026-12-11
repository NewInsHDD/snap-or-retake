"""Fast strict-fold pilot runner (default: folds 0 and 2, 5 epochs, last-epoch policy).

Same pixels, folds, optimizer groups, loss scaling, FP16 retry and clipping as the
aws_l4_human_defects_weak_v1 parent. One change per experiment via CLI flags.
Outputs (per run, immutable): runs/<name>/{config.json, fold*/epochs.csv, fold*/final.pt,
fold*/val_private.csv, summary.json}; aggregate row appended to results.csv.
Stop flag: create experiments/fast/STOP to stop at the next epoch boundary.
"""
import argparse, hashlib, json, math, os, sys, time, gc
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from src.config import seed_everything, autocast
from src.data import Photos, assign_folds, worker_init
from src.optim import param_groups, lr_at
from models import Net, TVNet

PROJECT = Path('/home/ec2-user/SageMaker/snap-or-retake')
RAW = PROJECT / 'cache/raw_links/9ce39b81ef0b1e47'
CACHES = {1024: PROJECT / 'cache/resize1024/9ce39b81ef0b1e47_f68a7c1dc1fa',
          1536: PROJECT / 'cache/resize1536/9ce39b81ef0b1e47_samefn'}
WEIGHTS = PROJECT / 'cache/torch/hub/checkpoints/convnext_tiny-983f1562.pth'
EXPECTED_SPLIT = '6a7b4541915a56ac145031891e24b6d351caf333216d1913352ae7d9318e6947'
RUNS = HERE / 'runs'
STOP = HERE / 'STOP'
EMA = 0.98   # per-step EMA of weights, evaluated on the side (does not affect training)


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''): h.update(c)
    return h.hexdigest()


def source_hash():
    h = hashlib.sha256()
    for p in sorted([HERE / 'fast.py', HERE / 'models.py', *(HERE / 'src').glob('*.py')]):
        h.update(p.name.encode()); h.update(p.read_bytes())
    return h.hexdigest()[:16]


def atomic(path, write):
    tmp = Path(str(path) + '.tmp'); write(tmp); os.replace(tmp, path)


def table():
    t = pd.read_csv(RAW / 'train.csv')
    t['fold'] = assign_folds(t, 'group_strict', 4)
    sig = hashlib.sha256(''.join(f'{r.image_id},{int(r.fold)},{int(r.eval_ok)}\n'
                                 for r in t.sort_values('image_id').itertuples()).encode()).hexdigest()
    assert sig == EXPECTED_SPLIT, 'fold fingerprint mismatch'
    for k in range(4):
        tr, va = t[t.fold != k], t[t.fold == k]
        for c in ['group_strict', 'page_id', 'layout_id', 'photographer']:
            assert set(tr[c]).isdisjoint(va[c]), (c, k)
    return t


def paths(cfg, ids, split='train'):
    root = CACHES[cfg['cache_size']] / f"{split}_{cfg['cache_size']}"
    return [root / f'{i}.jpg' for i in ids]


class Weighted(torch.utils.data.Dataset):
    """Labelled rows (weight 1) followed by pseudo-labelled test rows (weight w)."""
    def __init__(self, a, b, w):
        self.a, self.b, self.w = a, b, w
    def __len__(self): return len(self.a) + len(self.b)
    def __getitem__(self, i):
        if i < len(self.a): x, y = self.a[i]; return x, y, torch.tensor(1.)
        x, y = self.b[i - len(self.a)]; return x, y, torch.tensor(self.w)


def loader(cfg, rows, train, epoch=0, pseudo=None):
    ds = Photos(paths(cfg, rows.image_id), rows.usability, cfg['image_size'], train, cfg['max_shift'])
    if pseudo is not None:
        ds = Weighted(ds, Photos(paths(cfg, pseudo.image_id, 'test'), pseudo.pred, cfg['image_size'], train,
                                 cfg['max_shift']), cfg['pseudo_weight'])
    return DataLoader(ds, batch_size=cfg['batch_size'] if train else 2, shuffle=train, drop_last=train,
                      num_workers=cfg['workers'], pin_memory=True, worker_init_fn=worker_init,
                      generator=torch.Generator().manual_seed(cfg['seed'] + 1009 * epoch))


def build(cfg, prior):
    if cfg.get('arch', 'convnext_tiny') != 'convnext_tiny':
        torch.hub.set_dir(str(PROJECT / 'cache/torch/hub'))
        m = TVNet(cfg['arch'], prior, 2, cfg['channels_last'])
        if cfg.get('weights'):   # e.g. ImageNet-22k->1k ConvNeXt-S converted to torchvision keys
            sd = torch.load(PROJECT / cfg['weights'], map_location='cpu', weights_only=True)
            enc = {k: v for k, v in sd.items() if k.startswith('features.')}
            enc.update({'norm.' + k.removeprefix('classifier.0.'): v for k, v in sd.items() if k.startswith('classifier.0.')})
            m.encoder.load_state_dict(enc, strict=True)
        return m.to(memory_format=torch.channels_last) if cfg['channels_last'] else m
    m = Net(cfg['head'], prior, 2, cfg['channels_last'], cfg.get('drop_path', 0.))
    sd = torch.load(PROJECT / cfg['weights'] if cfg.get('weights') else WEIGHTS, map_location='cpu', weights_only=True)
    enc = {k: v for k, v in sd.items() if k.startswith('features.')}
    enc.update({'norm.' + k.removeprefix('classifier.0.'): v for k, v in sd.items() if k.startswith('classifier.0.')})
    m.encoder.load_state_dict(enc, strict=True)
    if cfg['channels_last']:
        m = m.to(memory_format=torch.channels_last)
    return m


def llrd_groups(model, wd, lr, decay):
    """Layer-wise LR decay by ConvNeXt stage: head/final norm x1, stage4 x d, stage3 x d^2, stage2 x d^3, stem+stage1 x d^4."""
    depth = {0: 4, 1: 4, 2: 3, 3: 3, 4: 2, 5: 2, 6: 1, 7: 1}
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad: continue
        d = depth[int(name.split('.')[2])] if name.startswith('encoder.features.') else 0
        key = (d, p.ndim > 1)
        groups.setdefault(key, {'params': [], 'weight_decay': wd if p.ndim > 1 else 0., 'lr': lr * decay ** d})['params'].append(p)
    return list(groups.values())


@torch.inference_mode()
def predict(model, dl, cfg):
    model.eval(); out = []
    for x, _ in dl:
        with autocast(torch.device('cuda'), True, cfg['precision']):
            out.append(model(x.cuda(non_blocking=True)).float().sigmoid().cpu())
    return torch.cat(out).numpy().astype(np.float64)


def update(model, opt, scaler, cfg, x, y, w=None):
    opt.zero_grad(set_to_none=True); total = 0.
    mb = cfg['micro_batch_size']
    for s in range(0, len(x), mb):
        with autocast(torch.device('cuda'), True, cfg['precision']):
            out = model(x[s:s + mb].cuda(non_blocking=True))
        if w is None:
            loss = torch.nn.functional.mse_loss(out.float().sigmoid(), y[s:s + mb].cuda(), reduction='sum') / len(x)
        else:
            loss = (w[s:s + mb].cuda() * (out.float().sigmoid() - y[s:s + mb].cuda()) ** 2).sum() / len(x)
        if not torch.isfinite(loss): raise RuntimeError('non-finite loss')
        scaler.scale(loss).backward(); total += loss.item()
    scaler.unscale_(opt); norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    old = scaler.get_scale(); scaler.step(opt); scaler.update()
    skipped = scaler.get_scale() < old
    if not skipped and not torch.isfinite(norm): raise RuntimeError('non-finite grad without skip')
    return total, skipped


def teacher_test(cfg, fold):
    """Test-photo predictions of the fold-k model of a teacher run (fold-safe: it never saw fold k labels)."""
    d = RUNS / cfg['pseudo'] / f'fold{fold}'; f = d / 'test_pred.csv'
    if not f.exists():
        ck = torch.load(d / 'final.pt', map_location='cpu', weights_only=False); tc = ck['cfg']
        m = Net(tc['head'], .5, 2, tc['channels_last']); m.load_state_dict(ck['model']); m = m.cuda()
        if tc['channels_last']: m = m.to(memory_format=torch.channels_last)
        te = pd.read_csv(RAW / 'sample_submission.csv')[['image_id']]
        dl = DataLoader(Photos(paths(tc, te.image_id, 'test'), None, tc['image_size'], False), batch_size=2,
                        num_workers=cfg['workers'])
        te['pred'] = predict(m, dl, tc); atomic(f, lambda g: te.to_csv(g, index=False))
        del m; gc.collect(); torch.cuda.empty_cache()
    return pd.read_csv(f)


def train_fold(cfg, t, fold, out):
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'val_private.csv').exists():
        print('already complete', out, flush=True); return
    tr = t[t.fold != fold].reset_index(drop=True); va = t[t.fold == fold].reset_index(drop=True)
    ok = va.eval_ok.to_numpy() == 1
    pseudo = teacher_test(cfg, fold) if cfg.get('pseudo') else None
    seed_everything(cfg['seed'])
    model = build(cfg, float(tr.usability.mean())).cuda()
    groups = param_groups(model, cfg['weight_decay'], base_lr=cfg['lr'])
    if cfg.get('llrd'):
        groups = llrd_groups(model, cfg['weight_decay'], cfg['lr'], cfg['llrd'])
    opt = torch.optim.AdamW(groups, lr=cfg['lr'])
    ema = {k: v.detach().float().clone() for k, v in model.state_dict().items()}   # side evaluation only
    steps = (len(tr) + (0 if pseudo is None else len(pseudo))) // cfg['batch_size']; total = cfg['epochs'] * steps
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
        ema = {k: v.cuda() for k, v in s['ema'].items()} if 'ema' in s else ema
        print(f'resume fold{fold} at epoch {start}', flush=True)
    val_dl = loader(cfg, va, False)
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(start, cfg['epochs'] + 1):
        if STOP.exists(): raise SystemExit(f'STOP flag present; paused before fold{fold} epoch {epoch}')
        seed_everything(cfg['seed'] + 1009 * epoch); model.train(); tick = time.monotonic()
        mse = 0.; retries = 0
        for step, (x, y, *w) in enumerate(loader(cfg, tr, True, epoch, pseudo), 1):
            for _ in range(6):
                v, skipped = update(model, opt, scaler, cfg, x, y, w[0] if w else None); retries += int(skipped)
                if not skipped: break
            if skipped: raise RuntimeError('6 AMP overflows on one batch')
            sched.step(); mse += v
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    if v.dtype.is_floating_point: ema[k].mul_(EMA).add_(v.float(), alpha=1 - EMA)
        p = predict(model, val_dl, cfg)
        row = {'epoch': epoch, 'train_step_rmse': math.sqrt(mse / steps),
               'val_rmse': float(np.sqrt(np.mean((p[ok] - va.usability.to_numpy()[ok]) ** 2))),
               'lr_end': sched.get_last_lr()[0], 'amp_retries': retries, 'seconds': time.monotonic() - tick,
               'peak_gib': torch.cuda.max_memory_allocated() / 2 ** 30}
        curves.append(row); print(f'{cfg["name"]} fold{fold}', json.dumps(row), flush=True)
        atomic(out / 'epochs.csv', lambda f: pd.DataFrame(curves).to_csv(f, index=False))
        if epoch < cfg['epochs']:
            atomic(resume, lambda f: torch.save({'cfg': cfg, 'epoch': epoch, 'model': model.state_dict(), 'opt': opt.state_dict(),
                                                 'sched': sched.state_dict(), 'scaler': scaler.state_dict(), 'curves': curves, 'ema': ema}, f))
    # fixed policy: last epoch
    atomic(out / 'final.pt', lambda f: torch.save({'cfg': cfg, 'fold': fold, 'model': model.state_dict()}, f))
    rows = va[['image_id', 'fold', 'eval_ok', 'family', 'usability', 'size_pt']].copy(); rows['pred'] = p
    atomic(out / 'val_private.csv', lambda f: rows.to_csv(f, index=False))
    raw = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict({k: ema[k].to(raw[k].dtype) for k in raw})
    re = rows.copy(); re['pred'] = predict(model, val_dl, cfg)
    atomic(out / 'val_private_ema.csv', lambda f: re.to_csv(f, index=False))
    atomic(out / 'final_ema.pt', lambda f: torch.save({'cfg': cfg, 'fold': fold, 'model': model.state_dict(), 'ema_decay': EMA}, f))
    model.load_state_dict(raw)
    json.dump({'fold': fold, 'val_rmse': curves[-1]['val_rmse'], 'trainable_params': trainable,
               'optimizer_lrs': sorted({g['initial_lr'] for g in opt.param_groups}),
               'checkpoint_sha256': sha_file(out / 'final.pt'), 'amp_retries_total': sum(c['amp_retries'] for c in curves),
               'minutes': sum(c['seconds'] for c in curves) / 60}, open(out / 'summary.json', 'w'), indent=1)
    resume.unlink(missing_ok=True)
    del model, opt; gc.collect(); torch.cuda.empty_cache()


def metrics(df):
    e = df.pred - df.usability
    return {'n': len(df), 'rmse': float(np.sqrt((e ** 2).mean())), 'bias': float(e.mean()), 'sse': float((e ** 2).sum())}


def report(name, folds, base):
    run = RUNS / name
    df = pd.concat([pd.read_csv(run / f'fold{f}' / 'val_private.csv') for f in folds]); df = df[df.eval_ok == 1]
    rep = {'pooled': metrics(df), **{f'fold{f}': metrics(df[df.fold == f]) for f in folds}}
    bins = pd.cut(df.usability, [-.01, .2, .4, .6, .8, 1.01], labels=['<.2', '.2-.4', '.4-.6', '.6-.8', '>.8'])
    rep['bins'] = {str(b): metrics(g) for b, g in df.groupby(bins, observed=True)}
    rep['family'] = {f: metrics(g) for f, g in df.groupby('family')}
    rep['small_text_<=8pt'] = metrics(df[df.size_pt <= 8])
    if base and base != name and all((RUNS / base / f'fold{f}' / 'val_private.csv').exists() for f in folds):
        b = pd.concat([pd.read_csv(RUNS / base / f'fold{f}' / 'val_private.csv') for f in folds]); b = b[b.eval_ok == 1]
        m = b.merge(df[['image_id', 'pred']], on='image_id', suffixes=('_base', ''), validate='one_to_one')
        eb = (m.pred_base - m.usability).abs()
        hard = eb.nlargest(math.ceil(.056 * len(m))).index        # hard set fixed by the baseline only
        rep['vs_base'] = {'base': base, 'base_rmse': metrics(m.assign(pred=m.pred_base))['rmse'],
                          'hard_n': len(hard), 'hard_base_rmse': metrics(m.loc[hard].assign(pred=m.pred_base[hard]))['rmse'],
                          'hard_rmse': metrics(m.loc[hard])['rmse'],
                          'rest_base_rmse': metrics(m.drop(hard).assign(pred=m.drop(hard).pred_base))['rmse'],
                          'rest_rmse': metrics(m.drop(hard))['rmse'],
                          'per_fold_base': {f'fold{f}': metrics(g.assign(pred=g.pred_base))['rmse'] for f, g in m.groupby('fold')}}
    json.dump(rep, open(run / 'report.json', 'w'), indent=1)
    cfg = json.load(open(run / 'config.json'))
    minutes = sum(json.load(open(run / f'fold{f}' / 'summary.json'))['minutes'] for f in folds)
    row = {'name': name, 'time': time.strftime('%Y-%m-%d %H:%M'), 'change': cfg['note'], 'epochs': cfg['epochs'], 'seed': cfg['seed'],
           'folds': ''.join(map(str, folds)), 'pooled_rmse': round(rep['pooled']['rmse'], 6),
           **{f'fold{f}': round(rep[f'fold{f}']['rmse'], 6) for f in folds}, 'bias': round(rep['pooled']['bias'], 5),
           'rmse_lt0.2': round(rep['bins'].get('<.2', {}).get('rmse', float('nan')), 5),
           'hard_rmse': round(rep.get('vs_base', {}).get('hard_rmse', float('nan')), 5),
           'hard_base_rmse': round(rep.get('vs_base', {}).get('hard_base_rmse', float('nan')), 5),
           'base': base or '', 'base_rmse': round(rep.get('vs_base', {}).get('base_rmse', float('nan')), 6),
           'gpu_minutes': round(minutes, 1), 'source': cfg['source_hash']}
    res = HERE / 'results.csv'
    old = pd.read_csv(res) if res.exists() else pd.DataFrame()
    old = old[old.get('name', pd.Series(dtype=str)) != name] if len(old) else old
    pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(res, index=False)
    print('RESULT', json.dumps(row), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True); ap.add_argument('--note', required=True)
    ap.add_argument('--folds', type=int, nargs='+', default=[0, 2]); ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--head', default='meanmax'); ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--seed', type=int, default=42); ap.add_argument('--size', type=int, default=1024)
    ap.add_argument('--channels-last', action='store_true'); ap.add_argument('--base', default='')
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--drop-path', type=float, default=0.); ap.add_argument('--llrd', type=float, default=0.)
    ap.add_argument('--arch', default='convnext_tiny'); ap.add_argument('--precision', default='fp16')
    ap.add_argument('--pseudo', default=''); ap.add_argument('--pseudo-weight', type=float, default=.5)
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = True
    cfg = {'name': a.name, 'note': a.note, 'epochs': a.epochs, 'head': a.head, 'lr': a.lr, 'seed': a.seed,
           'cache_size': a.size, 'image_size': a.size, 'channels_last': a.channels_last, 'batch_size': 32,
           'micro_batch_size': 2, 'weight_decay': .01, 'warmup': .1, 'max_shift': 16, 'precision': a.precision,
           'workers': a.workers, 'source_hash': source_hash(), 'weights_sha256_prefix': '983f1562',
           'torch': torch.__version__}
    if a.drop_path: cfg['drop_path'] = a.drop_path
    if a.llrd: cfg['llrd'] = a.llrd
    if a.arch != 'convnext_tiny': cfg['arch'] = a.arch
    if a.pseudo:
        cfg.update(pseudo=a.pseudo, pseudo_weight=a.pseudo_weight)
    run = RUNS / a.name; run.mkdir(parents=True, exist_ok=True)
    if (run / 'config.json').exists():
        old = json.load(open(run / 'config.json'))
        assert {k: v for k, v in old.items() if k != 'source_hash'} == {k: v for k, v in cfg.items() if k != 'source_hash'}, 'config changed; new --name'
        cfg['source_hash'] = old['source_hash'] if old['source_hash'] == cfg['source_hash'] else cfg['source_hash']
    json.dump(cfg, open(run / 'config.json', 'w'), indent=1)
    t = table()
    for f in a.folds:
        train_fold(cfg, t, f, run / f'fold{f}')
    report(a.name, a.folds, a.base)


if __name__ == '__main__':
    main()
