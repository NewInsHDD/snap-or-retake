"""One strict-fold student; retain the parent's labeled batches and LR schedule."""
import os,json,time,math
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch.utils.data import DataLoader
from src.config import load_config,seed_everything
from src.data import assign_folds,worker_init,Photos,cache_path
class PseudoPhotos(Photos):
    def __init__(self,paths,targets,**kw):
        super().__init__(paths,targets[:,0],**kw);self.confidence=targets[:,1]
    def __getitem__(self,index):
        x,y=super().__getitem__(index);return x,torch.stack([y,torch.tensor(self.confidence[index],dtype=torch.float32)])
from src.model import build_model,load_checkpoint
from src.optim import param_groups,lr_at
from src.accumulation import backward_batch
from train_fold import loader,timed_predict,score
from preflight56 import pseudo_backward,pseudo_batch_sizes
class FixedBatches:
    def __init__(self,sampler,sizes):self.sampler=sampler;self.sizes=sizes
    def __len__(self):return len(self.sizes)
    def __iter__(self):
        indices=list(iter(self.sampler));offset=0
        for size in self.sizes:
            yield indices[offset:offset+size];offset+=size
        assert offset==len(indices)
ROOT=Path(os.environ['EXPERIMENT_DIR']);PILOT=ROOT.parent.parent;STORE=PILOT.parent.parent
def main():
    started=time.monotonic();cfg=load_config(ROOT/'config.yaml');t=cfg['train'];weight=cfg['pseudo_label']['weight'];fold=cfg['pseudo_label']['fold']
    seed_everything(cfg['seed'])
    table=pd.read_csv(Path(cfg['data']['raw'])/'train.csv')
    table['fold']=assign_folds(table,'group_strict',4)
    tr,va=table[table.fold!=fold],table[table.fold==fold]
    assert set(tr.group_strict).isdisjoint(va.group_strict)
    train=loader(cfg,tr,True);training_eval=loader(cfg,tr,False,2);valid=loader(cfg,va,False,2)
    pseudo=pd.read_csv(PILOT/f'inputs/pseudo_labels_fold{fold}.csv')
    pdl=None;size=math.ceil(len(pseudo)/len(train))
    if weight:
        paths=[cache_path(cfg,'test',i) for i in pseudo.image_id]
        pseudo_dataset=PseudoPhotos(paths,np.column_stack([pseudo.usability,pseudo.confidence if cfg['pseudo_label']['confidence'] else np.ones(len(pseudo))]),size=1024,augment=True,max_shift=t['max_shift'])
        gen=torch.Generator().manual_seed(4242)
        sampler=torch.utils.data.RandomSampler(pseudo_dataset,generator=gen)
        pdl=DataLoader(pseudo_dataset,batch_sampler=FixedBatches(sampler,pseudo_batch_sizes(len(pseudo),len(train))),num_workers=2,persistent_workers=True,pin_memory=True,worker_init_fn=worker_init,generator=gen)
        assert len(pdl)==len(train)
    model=build_model(cfg,prior=float(tr.usability.mean())).cuda()
    opt=torch.optim.AdamW(param_groups(model,t['weight_decay'],base_lr=t['lr']),lr=t['lr'])
    sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:lr_at(s,12*len(train),.1))
    scaler=torch.amp.GradScaler('cuda')
    assert all(p.requires_grad for p in model.encoder.parameters())
    initial=model.encoder['features'][0][0].weight.detach().cpu().clone()
    (ROOT/'initialization.json').write_text(json.dumps(dict(initial_stem_sha256=__import__('hashlib').sha256(initial.numpy().tobytes()).hexdigest(),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),optimizer_groups=[dict(lr=g['lr'],weight_decay=g['weight_decay'],parameter_count=sum(p.numel() for p in g['params'])) for g in opt.param_groups]),indent=2))
    step_rows=[]
    torch.cuda.reset_peak_memory_stats();curves=[]
    for epoch in range(1,13):
        (ROOT/'status.json').write_text(json.dumps(dict(stage='training',fold=fold,epoch=epoch,pseudo_weight=weight),indent=2))
        model.train();tick=time.monotonic();real_sum=0.;pseudo_sum=0.;real_n=0;pseudo_n=0;skips=0;real_contrib=0.;pseudo_contrib=0.
        pseudo_iter=iter(pdl) if pdl is not None else None
        for index,(x,y) in enumerate(train,1):
            opt.zero_grad(set_to_none=True)
            real_loss=backward_batch(model,x,y,torch.device('cuda'),True,2,scaler,'fp16')
            real_sum+=real_loss*len(y);real_n+=len(y)
            if pseudo_iter is not None:
                px,py=next(pseudo_iter)
                pseudo_loss,pseudo_weighted=pseudo_backward(model,px,py[:,0],weight,scaler,'cuda',True,confidence=py[:,1])
                pseudo_sum+=pseudo_loss*len(py);pseudo_n+=len(py)
            real_contrib+=real_loss;pseudo_contrib+=weight*pseudo_weighted if pseudo_iter is not None else 0.
            step_rows.append(dict(epoch=epoch,update=index,supervised_mean=real_loss,pseudo_mean=pseudo_loss if pseudo_iter is not None else 0.,supervised_contribution=real_loss,pseudo_contribution=weight*pseudo_weighted if pseudo_iter is not None else 0.,real_n=len(y),pseudo_n=len(py) if pseudo_iter is not None else 0))
            if not math.isfinite(real_loss) or not math.isfinite(pseudo_loss):raise FloatingPointError('Nonfinite loss')
            scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            old=scaler.get_scale();scaler.step(opt);scaler.update()
            skipped=scaler.get_scale()<old;skips+=int(skipped)
            step_rows[-1]['skipped_update']=bool(skipped)
            if skipped:raise RuntimeError('Skipped optimizer update; matched update count would be broken')
            if not skipped:sch.step()
            if index==1 or index%10==0:
                print(ROOT.name,'epoch',epoch,'batch',index,'/',len(train),'seconds',time.monotonic()-tick,flush=True)
        if pdl is not None:assert pseudo_n==1628
        pd.DataFrame(step_rows).to_csv(ROOT/f'logs/fold{fold}_steps.csv',index=False)
        train_rmse=None
        if epoch in [6,12]:
            tp,_=timed_predict(model,training_eval);train_rmse=score(tr,tp)
        val,_=timed_predict(model,valid)
        row=dict(epoch=epoch,real_train_rmse=train_rmse,real_step_rmse=math.sqrt(real_sum/real_n),
            pseudo_step_rmse=math.sqrt(pseudo_sum/pseudo_n) if pseudo_n else None,
            supervised_contribution_mean=real_contrib/len(train),pseudo_contribution_mean=pseudo_contrib/len(train),real_photos_seen=real_n,pseudo_photos_seen=pseudo_n,val_rmse_all=score(va,val),
            val_rmse_eval_ok=score(va,val,va.eval_ok.to_numpy()==1),skipped_updates=skips,
            seconds=time.monotonic()-tick,lr=max(sch.get_last_lr()),peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated())
        curves.append(row);pd.DataFrame(curves).to_csv(ROOT/f'logs/fold{fold}_epochs.csv',index=False);print(row,flush=True)
    ck=ROOT/f'checkpoints/convnext_pseudo_fold{fold}_seed42.pt'
    torch.save(dict(config=cfg,state_dict=model.state_dict(),fold=fold,epoch=12,pseudo_weight=weight),ck)
    rows=va[['image_id','usability','eval_ok','family','fold']].copy();rows['pred']=val
    rows.to_csv(ROOT/f'predictions/fold{fold}_val.csv',index=False)
    assert not torch.equal(initial,model.encoder['features'][0][0].weight.detach().cpu())
    del model,opt,sch,scaler;torch.cuda.empty_cache()
    restored,saved_cfg=load_checkpoint(ck);assert saved_cfg==cfg
    restored=restored.cuda().eval()
    check,_=timed_predict(restored,loader(cfg,va.iloc[:8],False,2))
    np.testing.assert_array_equal(check,val[:8])
    single,_=timed_predict(restored,loader(cfg,va.iloc[:8],False,1))
    np.testing.assert_allclose(single,val[:8],rtol=0,atol=2e-6)
    test=pd.read_csv(Path(cfg['data']['raw'])/'sample_submission.csv')[['image_id']]
    ds=Photos([cache_path(cfg,'test',i) for i in test.image_id],size=1024,augment=False)
    dl=DataLoader(ds,batch_size=1,num_workers=2,pin_memory=True)
    test_pred,_=timed_predict(restored,dl)
    assert len(test_pred)==1628 and np.isfinite(test_pred).all() and ((0<=test_pred)&(test_pred<=1)).all()
    test['pred']=test_pred;test.to_csv(ROOT/f'predictions/fold{fold}_test.csv',index=False)
    summary=dict(stage='complete',fold=fold,pseudo_weight=weight,val_rmse=curves[-1]['val_rmse_eval_ok'],
        total_seconds=time.monotonic()-started,checkpoint_reload='exact first 8 validation predictions; final test batch1',peak_gpu_bytes=torch.cuda.max_memory_allocated(),
        supervised_contribution=curves[-1]['supervised_contribution_mean'],pseudo_contribution=curves[-1]['pseudo_contribution_mean'],
        real_training_rows=len(tr),pseudo_training_rows=len(pseudo) if weight else 0,
        skipped_updates_total=sum(r['skipped_updates'] for r in curves))
    (ROOT/'results.json').write_text(json.dumps(summary,indent=2));(ROOT/'status.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':main()
