"""Fold-safe teacher provenance, parent equivalence, and separate-mean gradient check."""
import os,json,hashlib,copy,math,shutil
from pathlib import Path
import numpy as np,pandas as pd,torch,yaml
from PIL import Image
from src.data import assign_folds,cache_path
ROOT=Path(os.environ['EXPERIMENT_DIR']);STORE=ROOT.parent.parent
COMPONENTS=[(36,.5),(38,.3),(34,.2)]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pseudo_batch_sizes(n,steps):
    size=math.ceil(n/steps)
    if math.ceil(n/size)==steps:return [size]*(steps-1)+[n-size*(steps-1)]
    q,rem=divmod(n,steps)
    return [q+1]*rem+[q]*(steps-rem)
def pseudo_backward(model,x,y,weight,scaler=None,device='cpu',amp=False,confidence=None):
    n=len(y);raw=weighted=0.
    if confidence is None:confidence=torch.ones(n)
    for offset in range(0,n,2):
        a=x[offset:offset+2].to(device);b=y[offset:offset+2].to(device)
        c=confidence[offset:offset+2].to(device)
        with torch.autocast(device_type=device,enabled=amp,dtype=torch.float16):p=model(a)
        e=(p.float().sigmoid()-b.float()).square()
        loss=weight*(e*c).sum()/n
        if scaler is None:loss.backward()
        else:scaler.scale(loss).backward()
        raw+=float(e.detach().sum());weighted+=float((e*c).detach().sum())
    return raw/n,weighted/n

def main():
    parent=ROOT.parent/'20261206_plan52_pseudo_fold2'
    cfg=yaml.safe_load((parent/'pseudo_weight02/config.yaml').read_text())
    table=pd.read_csv(STORE/'data/raw/train.csv');table['fold']=assign_folds(table,'group_strict',4)
    sample=pd.read_csv(STORE/'data/raw/sample_submission.csv')[['image_id']]
    assert len(table)==1841 and len(sample)==1628
    assert table.image_id.is_unique and sample.image_id.is_unique and set(table.image_id).isdisjoint(sample.image_id)
    table.to_csv(ROOT/'inputs/original_fold_assignment.csv',index=False)
    records=[]
    audit=ROOT.parent/'20261206_coverage_audit_584/tables/unfamiliarity_per_validation_photo.csv'
    shutil.copyfile(audit,ROOT/'inputs/unfamiliarity_per_validation_photo.csv')
    for number in [32,34,36,38]:
        reference=next(ROOT.parent.glob(f'*plan{number}_*'));dest=ROOT/f'inputs/exp{number}';dest.mkdir(exist_ok=True)
        for path in (reference/'predictions').glob('fold*.csv'):shutil.copyfile(path,dest/path.name)
        for path in (reference/'logs').glob('*epochs.csv'):shutil.copyfile(path,dest/path.name)
        if (reference/'config.yaml').exists():shutil.copyfile(reference/'config.yaml',dest/'config.yaml')
    dest=ROOT/'inputs/historical_exp52';dest.mkdir(exist_ok=True)
    for path in ['comparison.csv','results.json','preflight.json'] :shutil.copyfile(parent/path,dest/path)
    for name in ['control','pseudo_weight02']:
        for path in (parent/name/'predictions').glob('*.csv'):shutil.copyfile(path,dest/(name+'_'+path.name))
    for fold in range(4):
        va=table[table.fold==fold];tr=table[table.fold!=fold]
        assert set(tr.group_strict).isdisjoint(va.group_strict)
        frame=sample.copy();pseudo=np.zeros(len(sample));provenance=[]
        for number,weight in COMPONENTS:
            root=next(ROOT.parent.glob(f'*plan{number}_*'));path=root/f'predictions/fold{fold}_test.csv'
            ckpath=list((root/'checkpoints').glob(f'*fold{fold}*.pt'));assert len(ckpath)==1
            ck=torch.load(ckpath[0],map_location='cpu',weights_only=True)
            assert ck['fold']==fold and ck['epoch']==12
            assert ck['config']['split']==cfg['split'];del ck
            heldout=pd.read_csv(root/f'predictions/fold{fold}_val.csv')
            assert set(heldout.image_id)==set(va.image_id)
            pred=pd.read_csv(path).set_index('image_id')
            assert pred.index.is_unique and set(pred.index)==set(sample.image_id)
            values=pred.loc[sample.image_id,'pred'].to_numpy()
            assert np.isfinite(values).all() and ((values>=0)&(values<=1)).all()
            frame[f'exp{number}']=values;pseudo+=weight*values
            provenance.append(dict(experiment=number,weight=weight,fold=fold,predictions=str(path),prediction_sha256=digest(path),checkpoint=str(ckpath[0]),checkpoint_sha256=digest(ckpath[0]),validation_ids_verified=True))
        frame['usability']=pseudo
        frame['teacher_disagreement']=np.sqrt(sum(w*(frame[f'exp{n}'].to_numpy()-pseudo)**2 for n,w in COMPONENTS))
        reliability=np.maximum(.25,1/(1+(frame.teacher_disagreement.to_numpy()/.05)**2))
        frame['confidence']=reliability/reliability.mean()
        frame['teacher_fold']=fold;frame.to_csv(ROOT/f'inputs/pseudo_labels_fold{fold}.csv',index=False)
        if fold==2:
            old=pd.read_csv(parent/'inputs/pseudo_labels_fold2.csv').set_index('image_id')
            np.testing.assert_allclose(frame.usability,old.loc[frame.image_id,'usability'],rtol=0,atol=2e-16)
        tr.to_csv(ROOT/f'inputs/fold{fold}_real_training_ids.csv',index=False)
        va.to_csv(ROOT/f'inputs/fold{fold}_validation_ids.csv',index=False)
        steps=len(tr)//32;sizes_pseudo=pseudo_batch_sizes(len(sample),steps);assert len(sizes_pseudo)==steps and sum(sizes_pseudo)==len(sample)
        for variant,weight in [('weight02',.2),('weight05',.5),('weight10',1.),('confidence05',.5)]:
            dest=ROOT/variant/f'fold{fold}'
            for d in ['logs','predictions','checkpoints']:(dest/d).mkdir(parents=True,exist_ok=True)
            c=copy.deepcopy(cfg);c['experiment_number']=56;c['description']=f'{variant} fold{fold}'
            c['pseudo_label']=dict(fold=fold,weight=weight,confidence=variant=='confidence05',objective='mean(real squared errors) + weight * mean(confidence * pseudo squared errors)',sampling=cfg['pseudo_label']['sampling'],teacher=f'fold{fold}: 50% Exp36 + 30% Exp38 + 20% Exp34')
            (dest/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
        records.append(dict(fold=fold,train_rows=len(tr),val_rows=len(va),updates_per_epoch=steps,total_updates=12*steps,pseudo_batch_sizes=sizes_pseudo,teacher_components=provenance))
    # Full cache header audit; use the same parent 1024 cache, never native/test text.
    sizes={}
    for split,rows in [('train',table),('test',sample)]:
        counts={}
        for i in rows.image_id:
            path=cache_path(cfg,split,i)
            with Image.open(path) as im:wh=im.size
            assert max(wh)==1024,(path,wh)
            counts[str(wh)]=counts.get(str(wh),0)+1
        sizes[split]=counts
    torch.manual_seed(42);m=torch.nn.Sequential(torch.nn.Linear(3,1),torch.nn.Flatten(0))
    x=torch.rand(6,3);y=torch.rand(6);px=torch.rand(5,3);py=torch.rand(5);conf=torch.tensor([.25,.5,.75,1.,1.5])
    for w in [.2,.5,1.]:
        for c in [torch.ones(5),conf]:
            m.zero_grad(set_to_none=True)
            objective=(m(x).sigmoid()-y).square().mean()+w*((m(px).sigmoid()-py).square()*c).mean()
            objective.backward();expected=[p.grad.clone() for p in m.parameters()];m.zero_grad(set_to_none=True)
            pseudo_backward(m,x,y,1);pseudo_backward(m,px,py,w,confidence=c)
            for p,g in zip(m.parameters(),expected):torch.testing.assert_close(p.grad,g,rtol=1e-5,atol=1e-7)
    from src.model import build_model
    from src.config import seed_everything
    seed_everything(42);model=build_model(cfg)
    assert all(p.requires_grad for p in model.encoder.parameters())
    weights=Path(os.environ['TORCH_HOME'])/'hub/checkpoints/convnext_tiny-983f1562.pth'
    pretrained=torch.load(weights,map_location='cpu',weights_only=True)
    for key,value in model.encoder['features'].state_dict().items():torch.testing.assert_close(value,pretrained['features.'+key],rtol=0,atol=0)
    for key,value in model.encoder['norm'].state_dict().items():torch.testing.assert_close(value,pretrained['classifier.0.'+key],rtol=0,atol=0)
    parameter_count=sum(p.numel() for p in model.parameters() if p.requires_grad);del model,pretrained
    report=dict(passed=True,pretrained_encoder_exact=True,pretrained_origin='torchvision ConvNeXt_Tiny_Weights.IMAGENET1K_V1 https://download.pytorch.org/models/convnext_tiny-983f1562.pth',pretrained_sha256=digest(weights),trainable_parameters=parameter_count,folds=records,cached_dimensions=sizes,separate_mean_gradient_check=True,all_data_teacher_used=False,parent_fold2_labels_reused=True,
        deviation='Parent52 divided pseudo SSE by real batch size. New controlled arms use separate means; weight02 is rerun. Ordinary control reuses Exp38; parent52 historical results remain separate. Test inference batch size 1. Fold2 exact parent pseudo batches40x40+28; folds where fixed-size loader yields too few batches use balanced sizes (fold0/1:8x37+37x36) to pair every labeled update.',
        confidence_plan='Prepared only: teacher weighted SD; reliability=max(0.25,1/(1+(SD/0.05)^2)); normalize mean reliability to 1; pseudo weight0.5. All 1628 photographs retained. Fixed constants, no tuning.')
    (ROOT/'preflight.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
