"""One strict-fold student; retain the parent's labeled batches and LR schedule."""
import os,json,time,math
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch.utils.data import DataLoader
from src.config import load_config,seed_everything
from src.data import assign_folds,worker_init,Photos,cache_path
from src.model import build_model,load_checkpoint
from src.optim import param_groups,lr_at
from src.accumulation import backward_batch
from train_fold import loader,timed_predict,score
from preflight52 import weighted_backward
ROOT=Path(os.environ['EXPERIMENT_DIR']);PILOT=ROOT.parent;STORE=PILOT.parent.parent
def main():
    started=time.monotonic();cfg=load_config(ROOT/'config.yaml');t=cfg['train'];weight=cfg['pseudo_label']['weight']
    seed_everything(cfg['seed'])
    table=pd.read_csv(Path(cfg['data']['raw'])/'train.csv')
    table['fold']=assign_folds(table,'group_strict',4)
    tr,va=table[table.fold!=2],table[table.fold==2]
    assert set(tr.group_strict).isdisjoint(va.group_strict)
    train=loader(cfg,tr,True);training_eval=loader(cfg,tr,False,2);valid=loader(cfg,va,False,2)
    pseudo=pd.read_csv(PILOT/'inputs/pseudo_labels_fold2.csv')
    pdl=None;size=math.ceil(len(pseudo)/len(train))
    if weight:
        paths=[cache_path(cfg,'test',i) for i in pseudo.image_id]
        pdl=DataLoader(Photos(paths,pseudo.usability,size=1024,augment=True,max_shift=t['max_shift']),
            batch_size=size,shuffle=True,drop_last=False,num_workers=2,persistent_workers=True,pin_memory=True,
            worker_init_fn=worker_init,generator=torch.Generator().manual_seed(4242))
        assert len(pdl)==len(train)
    model=build_model(cfg,prior=float(tr.usability.mean())).cuda()
    opt=torch.optim.AdamW(param_groups(model,t['weight_decay'],base_lr=t['lr']),lr=t['lr'])
    sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:lr_at(s,12*len(train),.1))
    scaler=torch.amp.GradScaler('cuda')
    torch.cuda.reset_peak_memory_stats();curves=[]
    for epoch in range(1,13):
        (ROOT/'status.json').write_text(json.dumps(dict(stage='training',fold=2,epoch=epoch,pseudo_weight=weight),indent=2))
        model.train();tick=time.monotonic();real_sum=0.;pseudo_sum=0.;real_n=0;pseudo_n=0;skips=0
        pseudo_iter=iter(pdl) if pdl is not None else None
        for index,(x,y) in enumerate(train,1):
            opt.zero_grad(set_to_none=True)
            real_loss=backward_batch(model,x,y,torch.device('cuda'),True,2,scaler,'fp16')
            real_sum+=real_loss*len(y);real_n+=len(y)
            if pseudo_iter is not None:
                px,py=next(pseudo_iter)
                pseudo_loss=weighted_backward(model,px,py,weight,len(y),scaler,'cuda',True)
                pseudo_sum+=pseudo_loss*len(py);pseudo_n+=len(py)
            scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            old=scaler.get_scale();scaler.step(opt);scaler.update()
            skipped=scaler.get_scale()<old;skips+=int(skipped)
            if not skipped:sch.step()
            if index==1 or index%10==0:
                print(ROOT.name,'epoch',epoch,'batch',index,'/',len(train),'seconds',time.monotonic()-tick,flush=True)
        if pdl is not None:assert pseudo_n==1628
        train_rmse=None
        if epoch in [6,12]:
            tp,_=timed_predict(model,training_eval);train_rmse=score(tr,tp)
        val,_=timed_predict(model,valid)
        row=dict(epoch=epoch,real_train_rmse=train_rmse,real_step_rmse=math.sqrt(real_sum/real_n),
            pseudo_step_rmse=math.sqrt(pseudo_sum/pseudo_n) if pseudo_n else None,
            real_photos_seen=real_n,pseudo_photos_seen=pseudo_n,val_rmse_all=score(va,val),
            val_rmse_eval_ok=score(va,val,va.eval_ok.to_numpy()==1),skipped_updates=skips,
            seconds=time.monotonic()-tick,lr=max(sch.get_last_lr()),peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated())
        curves.append(row);pd.DataFrame(curves).to_csv(ROOT/'logs/fold2_epochs.csv',index=False);print(row,flush=True)
    ck=ROOT/'checkpoints/convnext_pseudo_fold2_seed42.pt'
    torch.save(dict(config=cfg,state_dict=model.state_dict(),fold=2,epoch=12,pseudo_weight=weight),ck)
    rows=va[['image_id','usability','eval_ok','family','fold']].copy();rows['pred']=val
    rows.to_csv(ROOT/'predictions/fold2_val.csv',index=False)
    del model,opt,sch,scaler;torch.cuda.empty_cache()
    restored,saved_cfg=load_checkpoint(ck);assert saved_cfg==cfg
    restored=restored.cuda().eval()
    check,_=timed_predict(restored,loader(cfg,va.iloc[:8],False,2))
    np.testing.assert_array_equal(check,val[:8])
    test=pd.read_csv(Path(cfg['data']['raw'])/'sample_submission.csv')[['image_id']]
    ds=Photos([cache_path(cfg,'test',i) for i in test.image_id],size=1024,augment=False)
    dl=DataLoader(ds,batch_size=2,num_workers=2,pin_memory=True)
    test_pred,_=timed_predict(restored,dl)
    assert len(test_pred)==1628 and np.isfinite(test_pred).all() and ((0<=test_pred)&(test_pred<=1)).all()
    test['pred']=test_pred;test.to_csv(ROOT/'predictions/fold2_test.csv',index=False)
    summary=dict(stage='complete',fold=2,pseudo_weight=weight,val_rmse=curves[-1]['val_rmse_eval_ok'],
        total_seconds=time.monotonic()-started,checkpoint_reload='exact first 8 validation predictions',
        real_training_rows=len(tr),pseudo_training_rows=len(pseudo) if weight else 0,
        skipped_updates_total=sum(r['skipped_updates'] for r in curves))
    (ROOT/'results.json').write_text(json.dumps(summary,indent=2));(ROOT/'status.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':main()
