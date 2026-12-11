"""Attest fold-specific teachers and verify weighted gradient accumulation."""
import os,json,hashlib,math
from pathlib import Path
import numpy as np,pandas as pd,torch,yaml
from src.data import assign_folds,cache_path
ROOT=Path(os.environ['EXPERIMENT_DIR']);STORE=ROOT.parent.parent
def weighted_backward(model,x,y,weight,normalizer,scaler=None,device='cpu',amp=False):
    squared=0.
    for a,b in zip(x.split(2),y.split(2)):
        with torch.autocast(device_type=device,enabled=amp,dtype=torch.float16):
            p=model(a.to(device))
        error=(p.float().sigmoid()-b.to(device).float()).square()
        loss=weight*error.sum()/normalizer
        if scaler is None:loss.backward()
        else:scaler.scale(loss).backward()
        squared+=float(error.detach().sum())
    return squared/len(y)
def main():
    cfg=yaml.safe_load((ROOT/'control/config.yaml').read_text())
    train=pd.read_csv(STORE/'data/raw/train.csv')
    train['fold']=assign_folds(train,'group_strict',4)
    tr=train[train.fold!=2];va=train[train.fold==2]
    sample=pd.read_csv(STORE/'data/raw/sample_submission.csv')[['image_id']]
    assert len(tr)==1315 and len(va)==526 and len(sample)==1628
    assert train.image_id.is_unique and sample.image_id.is_unique
    assert set(train.image_id).isdisjoint(sample.image_id)
    assert set(tr.group_strict).isdisjoint(va.group_strict)
    frame=sample.copy();pseudo=np.zeros(len(sample));provenance=[]
    for number,weight in [(36,.5),(38,.3),(34,.2)]:
        root=next(ROOT.parent.glob(f'*plan{number}_*'))
        path=root/'predictions/fold2_test.csv'
        checkpoint=list((root/'checkpoints').glob('*fold2*.pt'))
        assert len(checkpoint)==1
        ck=torch.load(checkpoint[0],map_location='cpu',weights_only=True)
        assert ck['fold']==2 and ck['epoch']==12
        assert ck['config']['split']['column']=='group_strict' and ck['config']['split']['n_folds']==4
        del ck
        teacher=pd.read_csv(path).set_index('image_id')
        assert teacher.index.is_unique and set(teacher.index)==set(sample.image_id)
        values=teacher.loc[sample.image_id,'pred'].to_numpy()
        assert np.isfinite(values).all() and ((values>=0)&(values<=1)).all()
        heldout=pd.read_csv(root/'predictions/fold2_val.csv')
        assert set(heldout.image_id)==set(va.image_id)
        frame[f'exp{number}']=values;pseudo+=weight*values
        provenance.append(dict(experiment=number,weight=weight,fold=2,test_predictions=str(path),
            prediction_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            checkpoint=str(checkpoint[0]),checkpoint_sha256=hashlib.sha256(checkpoint[0].read_bytes()).hexdigest()))
    frame['usability']=pseudo;frame['label_source']='pseudo';frame['teacher_fold']=2;frame['sample_weight']=.2
    frame.to_csv(ROOT/'inputs/pseudo_labels_fold2.csv',index=False)
    train[['image_id','fold','group_strict','eval_ok']].to_csv(ROOT/'inputs/original_fold_assignment.csv',index=False)
    for split,rows in [('train',train),('test',sample)]:
        for i in rows.image_id:assert cache_path(cfg,split,i).is_file()
    torch.manual_seed(42);model=torch.nn.Linear(3,1)
    class Scalar(torch.nn.Module):
        def __init__(self):super().__init__();self.head=model
        def forward(self,x):return self.head(x).squeeze(1)
    m=Scalar();real=torch.rand(6,3);test=torch.rand(5,3);yr=torch.rand(6);yp=torch.rand(5)
    objective=((m(real).sigmoid()-yr)**2).mean()+.2*((m(test).sigmoid()-yp)**2).sum()/len(real)
    objective.backward();expected=[p.grad.clone() for p in m.parameters()];m.zero_grad(set_to_none=True)
    weighted_backward(m,real,yr,1,len(real))
    weighted_backward(m,test,yp,.2,len(real))
    for p,g in zip(m.parameters(),expected):torch.testing.assert_close(p.grad,g,rtol=1e-5,atol=1e-7)
    steps=len(tr)//32;pseudo_batch=math.ceil(len(sample)/steps)
    assert math.ceil(len(sample)/pseudo_batch)==steps
    report=dict(passed=True,fold=2,real_training_images=len(tr),heldout_images=len(va),
        pseudo_training_images=len(sample),updates_per_epoch=steps,pseudo_batch_size=pseudo_batch,
        real_batch_size=32,epochs=12,total_optimizer_updates=steps*12,teacher_components=provenance,
        weighted_gradients_match_full_objective=True,teacher_uses_heldout_fold_labels=False,
        all_data_teacher_used=False,objective='(sum(real squared errors)+0.2*sum(pseudo squared errors))/real_batch_size',
        control_pseudo_weight=0,candidate_pseudo_weight=.2)
    (ROOT/'preflight.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)
if __name__=='__main__':main()
