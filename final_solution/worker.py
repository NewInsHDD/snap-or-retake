"""Portability adapter around the preserved final model/data/optimizer implementations."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pandas as pd
import torch
import yaml

BASE = Path('/repo/final_solution')
WORK = Path('/work')
RAW = Path('/raw')
WEIGHTS = Path('/weights')
KINDS = {'mobile': '27_mobilenet1536', 'convnext1536': '30_convnext1536_partial', 'convnext1024': '32_convnext1024_full', 'dino': '50_rectified_dinov2'}
PREFIX = {'mobile':'mobile1536_fold{}_seed42.pt', 'convnext1536':'convnext1536_fold{}_seed42.pt',
          'convnext1024':'convnext1024_fold{}_seed42.pt', 'dino':'dinov2b14_fold{}_epoch12.pt'}
torch.set_num_threads(4)
cv2.setNumThreads(1)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False))


def frame(split, limit=None):
    t = pd.read_csv(RAW / ('train.csv' if split == 'train' else 'sample_submission.csv'))
    if t.image_id.duplicated().any() or not t.image_id.map(lambda x: isinstance(x, str) and Path(x).name == x).all():
        raise ValueError('Invalid or duplicate image IDs')
    return t.iloc[:limit].copy() if limit else t


def source(model):
    directory = BASE / 'historical' / KINDS[model]
    sys.path.insert(0, str(directory / 'source'))
    if model == 'dino':
        sys.path.insert(0, '/opt/dinov2')
    os.environ['PYTHONPATH'] = str(directory / 'source') + (':'+'/opt/dinov2' if model=='dino' else '')
    return directory


def config(model):
    directory = source(model)
    if model == 'dino':
        c = json.loads((directory / 'config.json').read_text())
        c['data'].update(raw=str(RAW), cache=str(WORK / 'dino_cache'), source_root=str(WORK / 'rectified'))
        c['model']['weights'] = str(WEIGHTS / 'pretrained/dinov2_vitb14_pretrain.pth')
        c['train']['microbatch'] = 32
        target = WORK / 'dino_runtime'
        target.mkdir(exist_ok=True)
        write(target / 'config.json', c)
        os.environ['EXPERIMENT_DIR'] = str(target)
    else:
        c = yaml.safe_load((directory / 'config.yaml').read_text())
        c['data'].update(raw=str(RAW), work=str(WORK / 'cnn_cache'))
    return c


def train_selection(fold):
    # Assignment is recomputed from full released metadata; no stored fold/ID lookup.
    sys.path.insert(0, str(BASE / 'historical/32_convnext1024_full/source'))
    from src.data import assign_folds
    t = frame('train')
    t['fold'] = assign_folds(t, 'group_strict', 4)
    return t, t[t.fold != fold].iloc[:32], t[t.fold == fold].iloc[:2]


def rectify(split, rows):
    sys.path.insert(0, str(BASE / 'historical/automatic_rectification/source'))
    from segment92 import SegmentMethod
    from common92 import geometry, fallback
    torch.manual_seed(42)
    model = SegmentMethod(WEIGHTS, 'sam2')
    root = WORK / 'rectified' / split
    root.mkdir(parents=True, exist_ok=True)
    records = []
    for index, image_id in enumerate(rows.image_id, 1):
        src = RAW / split / f'{image_id}.jpg'
        digest = hashlib.sha256(src.read_bytes()).hexdigest()
        path = root / f'{image_id}.png'
        meta = root / f'{image_id}.json'
        if path.exists() and meta.exists():
            record = json.loads(meta.read_text())
            assert record['raw_sha256'] == digest, 'Raw image changed; use fresh work directory'
            records.append(record)
            dest=WORK/'dino_cache'/split/f'{image_id}.png'
            if not dest.exists():
                gray=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
                tensor=np.pad(cv2.resize(gray,(770,1089),interpolation=cv2.INTER_AREA),((1,2),(0,0)),constant_values=128)
                dest.parent.mkdir(parents=True,exist_ok=True)
                assert cv2.imwrite(str(dest),tensor,[cv2.IMWRITE_PNG_COMPRESSION,3])
            continue
        image = cv2.imread(str(src), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None:
            raise ValueError(f'JPEG decode failed: {src}')
        prediction = model(image, guided=False)  # runtime errors are fatal, not silent fallbacks
        q, H, why = None, None, None
        status = 'ok'
        try:
            if prediction.get('corners') is None:
                raise ValueError(prediction.get('error', 'no quad'))
            q, H, checks = geometry(prediction['corners'], image.shape)
            if not checks['valid'] or prediction.get('unreliable', False):
                status = 'fallback'
                why = checks['reasons']
                out, H = fallback(image)
            else:
                out = cv2.warpPerspective(image, H, (1024,1448), flags=cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_CONSTANT, borderValue=(128,128,128))
        except (ValueError, np.linalg.LinAlgError) as e:
            status, why = 'failed', str(e)
            out, H = fallback(image)
        assert out.shape == (1448,1024,3)
        assert cv2.imwrite(str(path), out)
        record = dict(image_id=image_id, raw_sha256=digest, status=status, reason=why,
                      corners=None if q is None else q.tolist(), transform=H.tolist(),
                      source_shape=list(image.shape), output_shape=list(out.shape))
        write(meta, record)
        records.append(record)
        # Exact historical DINO preparation: PNG color decode -> grayscale -> area resize -> pad.
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        tensor = np.pad(cv2.resize(gray,(770,1089),interpolation=cv2.INTER_AREA),((1,2),(0,0)),constant_values=128)
        dest = WORK / 'dino_cache' / split / f'{image_id}.png'
        dest.parent.mkdir(parents=True,exist_ok=True)
        assert cv2.imwrite(str(dest),tensor,[cv2.IMWRITE_PNG_COMPRESSION,3])
        print(f'{split} rectification {index}/{len(rows)} {status}',flush=True)
    # Exercise the deterministic fallback even if all real smoke images rectify successfully.
    blank, H = fallback(np.full((300,500,3),128,np.uint8))
    assert blank.shape==(1448,1024,3) and np.isfinite(H).all()
    write(WORK / f'rectification_{split}_summary.json',dict(records=records,fallback_function_checked=True))


def prepare_cnn(c, split, rows):
    from src.data import resize_photo, cache_path
    for image_id in rows.image_id:
        src = RAW / split / f'{image_id}.jpg'
        dest = cache_path(c,split,image_id)
        marker=dest.with_suffix('.sha256')
        digest=hashlib.sha256(src.read_bytes()).hexdigest()
        if not dest.exists() or not marker.exists() or marker.read_text()!=digest:
            resize_photo(src,dest,c['data']['cache_size'])
            marker.write_text(digest)


def predict(model, limit):
    c=config(model)
    rows=frame('test',limit)[['image_id']]
    predictions=[]
    if model=='dino':
        import core99
        cls=core99.Model99
    else:
        from src.model import load_checkpoint
        from src.data import Photos,cache_path
        from src.evaluate import predict as cnn_predict
        from torch.utils.data import DataLoader
        prepare_cnn(c,'test',rows)
    for fold in range(4):
        checkpoint=WEIGHTS/model/PREFIX[model].format(fold)
        if model=='dino':
            ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
            net=cls(pretrained=False);net.load_state_dict(ck['state_dict'],strict=True);del ck
            net=net.cuda().eval().requires_grad_(False)
            values=core99.predict(net,rows,32,'test')
            shape=[1,1092,770]
        else:
            net,saved=load_checkpoint(checkpoint)
            # Only replace filesystem locations in the original embedded config.
            for k in ['image_size','cache_size']:assert saved['data'][k]==c['data'][k]
            net=net.cuda().eval().requires_grad_(False)
            ds=Photos([cache_path(c,'test',i) for i in rows.image_id],size=c['data']['image_size'])
            dl=DataLoader(ds,batch_size=2,num_workers=2,pin_memory=True)
            if model=='convnext1024':
                original=[];mirror=[]
                with torch.inference_mode():
                    for x,_ in dl:
                        x=x.cuda(non_blocking=True)
                        with torch.autocast('cuda',dtype=torch.float16):
                            a=net(x);b=net(torch.flip(x,[-1]))
                        original.extend(a.float().sigmoid().cpu().numpy());mirror.extend(b.float().sigmoid().cpu().numpy())
                values=(np.asarray(original).astype(np.float64)+np.asarray(mirror).astype(np.float64))/2
                views=rows.copy();views['original']=original;views['horizontal_mirror']=mirror
                views.to_csv(WORK/f'{model}_fold{fold}_views.csv',index=False)
            else:values=cnn_predict(net,dl,True,'fp16')
            shape=[1,c['data']['image_size'],c['data']['image_size']]
        assert np.isfinite(values).all() and ((values>=0)&(values<=1)).all()
        part=rows.copy();part['pred']=values;part.to_csv(WORK/f'{model}_fold{fold}.csv',index=False)
        # Historical reports round-trip fold CSVs before the final component mean.
        predictions.append(values if model=='convnext1024' else pd.read_csv(WORK/f'{model}_fold{fold}.csv')['pred'].to_numpy())
        write(WORK/f'{model}_fold{fold}_check.json',dict(checkpoint=str(checkpoint),tensor_shape=shape,finite=True))
        del net;gc.collect();torch.cuda.empty_cache()
        print(model,'fold',fold,'complete',flush=True)
    result=rows.copy();result['pred']=np.mean(np.stack(predictions),axis=0)
    result.to_csv(WORK/f'{model}.csv',index=False)


def training(model, fold, smoke):
    c=config(model)
    manifest=json.loads((BASE/'checkpoints.json').read_text())
    required='dinov2_vitb14_pretrain.pth' if model=='dino' else ('mobilenet_v3_large-5c1a4163.pth' if model=='mobile' else 'convnext_tiny-983f1562.pth')
    initial=next(r for r in manifest['initialization_files'] if r['path'].endswith(required))
    initializer=WEIGHTS/initial['path']
    if not initializer.is_file() or hashlib.sha256(initializer.read_bytes()).hexdigest()!=initial['sha256']:
        raise ValueError('Missing/wrong initializer; run final_solution.weights download-initialization explicitly before offline training')
    from src.data import assign_folds
    t=frame('train');t['fold']=assign_folds(t,'group_strict',4)
    tr=t[t.fold!=fold];va=t[t.fold==fold]
    assert set(tr.group_strict).isdisjoint(va.group_strict)
    out=WORK/('smoke_'+model if smoke else 'training_'+model+f'_fold{fold}')
    out.mkdir(exist_ok=False)
    for folder in ['logs','checks','inputs','weights','predictions','checkpoints']:(out/folder).mkdir()
    if model=='dino':
        # Import after selecting the isolated output/config because core99 captures its root at import.
        os.environ['EXPERIMENT_DIR']=str(out)
        write(out/'config.json',c)
        t.to_csv(out/'inputs/training_metadata_and_folds.csv',index=False)
        write(out/'checks/runtime.json',{'microbatch':32})
        write(out/'inputs/sam_configuration.json',{'policy':'original_v1','source':'repository historical/automatic_rectification'})
        shutil_manifest=BASE/'historical/50_rectified_dinov2/licenses/pretrained_weights_manifest.json'
        (out/'weights/manifest.json').write_bytes(shutil_manifest.read_bytes())
        import core99
        if not smoke:
            subprocess.run([sys.executable,str(BASE/'historical/50_rectified_dinov2/source/train99.py'),'--fold',str(fold)],check=True)
            return
        core99.seed(42)
        ds=core99.Photos99(tr.iloc[:32],augment=True)
        x=torch.stack([ds[i][0] for i in range(32)]);y=torch.tensor(tr.iloc[:32].usability.to_numpy(),dtype=torch.float32)
        net=core99.Model99(float(tr.usability.mean()),pretrained=True).cuda().train()
        watched=next(p for n,p in net.named_parameters() if p.requires_grad and not n.startswith('head.') and p.ndim>=2)
        backbone_before=watched.detach().flatten()[:4096].clone()
        opt,groups=core99.optimizer_for(net)
        before=net.head.weight.detach().clone()
        opt.zero_grad(set_to_none=True);loss=core99.accumulated_backward(net,x,y,32)
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
        values=core99.predict(net,va.iloc[:2],32)
        ck=out/'checkpoints/smoke.pt';torch.save({'state_dict':net.state_dict(),'config':c},ck)
        restored=core99.Model99(pretrained=False).cuda();restored.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)['state_dict'])
        repeated=core99.predict(restored,va.iloc[:2],32)
    else:
        prepare_cnn(c,'train',tr.iloc[:32] if smoke else t)
        if not smoke:
            prepare_cnn(c,'test',frame('test'))
            (out/'config.yaml').write_text(yaml.safe_dump(c))
            os.environ['EXPERIMENT_DIR']=str(out)
            subprocess.run([sys.executable,str(BASE/'historical'/KINDS[model]/'source/train_fold.py'),'--fold',str(fold)],check=True)
            return
        prepare_cnn(c,'train',va.iloc[:2])
        from src.config import seed_everything
        from src.model import build_model,load_checkpoint
        from src.optim import param_groups
        from src.accumulation import backward_batch
        from src.data import Photos,cache_path
        from src.evaluate import predict as cnn_predict
        from torch.utils.data import DataLoader
        seed_everything(42)
        ds=Photos([cache_path(c,'train',i) for i in tr.iloc[:32].image_id],tr.iloc[:32].usability,c['data']['image_size'],True,16)
        x=torch.stack([ds[i][0] for i in range(32)]);y=torch.stack([ds[i][1] for i in range(32)])
        net=build_model(c,prior=float(tr.usability.mean())).cuda().train()
        watched=next(p for n,p in net.named_parameters() if p.requires_grad and not n.startswith('head.') and p.ndim>=2)
        backbone_before=watched.detach().flatten()[:4096].clone()
        opt=torch.optim.AdamW(param_groups(net,c['train']['weight_decay'],base_lr=c['train']['lr']),lr=c['train']['lr'])
        before=net.head.weight.detach().clone();opt.zero_grad(set_to_none=True)
        scaler=torch.amp.GradScaler('cuda')
        loss=backward_batch(net,x,y,torch.device('cuda'),True,2,scaler=scaler,precision='fp16')
        scaler.step(opt);scaler.update()
        dl=DataLoader(Photos([cache_path(c,'train',i) for i in va.iloc[:2].image_id],size=c['data']['image_size']),batch_size=2)
        values=cnn_predict(net,dl,True,'fp16')
        ck=out/'checkpoints/smoke.pt';torch.save({'state_dict':net.state_dict(),'config':c,'fold':fold},ck)
        restored,_=load_checkpoint(ck);restored=restored.cuda();repeated=cnn_predict(restored,dl,True,'fp16')
    changed=not torch.equal(before,net.head.weight)
    backbone_changed=not torch.equal(backbone_before,watched.detach().flatten()[:4096])
    assert changed and backbone_changed and np.isfinite(values).all()
    error=float(np.max(np.abs(values-repeated)))
    assert error<=1e-6
    write(out/'result.json',dict(model=model,fold=fold,train_n=len(tr),validation_n=len(va),effective_batch=32,
                               loss=float(loss),head_changed=changed,backbone_changed=backbone_changed,finite_validation=True,reload_max_abs_error=error,
                               optimizer_groups=[{'lr':g['lr'],'weight_decay':g['weight_decay']} for g in opt.param_groups]))


def blend(limit):
    ids=frame('test',limit)[['image_id']]
    data={}
    for model in KINDS:
        part=pd.read_csv(WORK/f'{model}.csv')
        assert list(part.image_id)==list(ids.image_id)
        data[model]=part.pred
    cnn=.5*data['convnext1536']+.3*data['convnext1024']+.2*data['mobile']
    # Original final assembly read its freshly written CNN CSV before blending DINO.
    cnn_frame=ids.copy();cnn_frame['cnn_prediction']=cnn
    cnn_frame.to_csv(WORK/'cnn.csv',index=False)
    cnn=pd.read_csv(WORK/'cnn.csv').cnn_prediction
    outputs=[]
    for dino,cnn_weight in [(.75,.25),(.9,.1)]:
        result=ids.copy();result['usability']=dino*data['dino']+cnn_weight*cnn
        assert np.isfinite(result.usability).all() and result.usability.between(0,1).all()
        path=WORK/f'submission_dino{round(dino*100)}_cnn{round(cnn_weight*100)}.csv'
        result.to_csv(path,index=False)
        outputs.append(dict(file=path.name,rows=len(result),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    write(WORK/'submission_checks.json',dict(outputs=outputs,diagnostic_subset=limit is not None,from_raw=True))


def audit_dependency_paths(tag):
    names=['src','src.data','src.optim','src.model','src.mobile','src.convnext','core99','segment92','common92','onnx92','sam2','dinov2']
    paths={name:str(getattr(sys.modules[name], '__file__', None)) for name in names if name in sys.modules}
    for name,path in paths.items():
        if name=='src' or name.startswith('src.'):
            if not Path(path).is_relative_to(BASE/'historical'):
                raise RuntimeError('Unexpected external project-src dependency: '+path)
    write(WORK/('dependency_paths_'+tag+'.json'), paths)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode');p.add_argument('--model',choices=KINDS);p.add_argument('--limit',type=int);p.add_argument('--fold',type=int,default=0);a=p.parse_args()
    if a.mode in ['rectify','rectify-training','rectify-smoke']:
        if a.mode=='rectify':rectify('test',frame('test',a.limit))
        elif a.mode=='rectify-training':
            rectify('train',frame('train'));rectify('test',frame('test'))
        else:
            _,tr,va=train_selection(a.fold);rectify('train',pd.concat([tr,va]))
    elif a.mode=='predict':predict(a.model,a.limit)
    elif a.mode=='blend':blend(a.limit)
    elif a.mode=='prepare-cnn':
        c=config(a.model);prepare_cnn(c,'train',frame('train'));prepare_cnn(c,'test',frame('test'))
    elif a.mode in ['train','train-smoke']:training(a.model,a.fold,a.mode=='train-smoke')
    else:raise ValueError(a.mode)

    audit_dependency_paths(a.mode+("_"+a.model if a.model else ""))
