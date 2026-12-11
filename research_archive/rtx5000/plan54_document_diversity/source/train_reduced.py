"""One strict fold of native-resolution S2D; fixed parent optimizer and schedule."""
import argparse
import json
import math
import os
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from src.config import load_config,seed_everything
from src.data import assign_folds,worker_init
from src.data import Photos,cache_path

def dataset(cfg,rows,split,augment):
    paths=[cache_path(cfg,split,i) for i in rows.image_id]
    labels=rows.usability if "usability" in rows else None
    return Photos(paths,labels,cfg["data"]["image_size"],augment,cfg["train"]["max_shift"])

from src.model import build_model,load_checkpoint
from src.optim import param_groups,lr_at
from src.accumulation import backward_batch
from src.evaluate import predict

ROOT=Path(os.environ['EXPERIMENT_DIR'])
CONFIG=ROOT/'config.yaml'

def loader(cfg,rows,augment=False,batch_size=None):
    g=torch.Generator().manual_seed(cfg['seed'])
    return DataLoader(dataset(cfg,rows,'train',augment),
        batch_size=batch_size or cfg['train']['batch_size'],shuffle=augment,drop_last=augment,
        num_workers=cfg['train']['num_workers'],pin_memory=True,generator=g,
        worker_init_fn=worker_init,persistent_workers=cfg['train']['num_workers']>0)

def timed_predict(model,dl):
    torch.cuda.synchronize()
    start=time.monotonic()
    p=predict(model,dl,True,'fp16')
    torch.cuda.synchronize()
    return p,time.monotonic()-start

def score(rows,p,mask=None):
    y=rows.usability.to_numpy(np.float64)
    if mask is not None: y,p=y[mask],p[mask]
    return float(np.sqrt(np.mean((p-y)**2)))

def train(fold):
    start=time.monotonic()
    cfg=load_config(CONFIG)
    t=cfg['train']
    seed_everything(cfg['seed'])
    table=pd.read_csv(Path(cfg['data']['raw'])/'train.csv')
    table['fold']=assign_folds(table,'group_strict',4)
    eligible=table.loc[table.fold!=fold]
    selected=pd.read_csv(ROOT/'selected_ids.csv')
    assert selected.image_id.is_unique and set(selected.image_id)<=set(eligible.image_id)
    tr,va=eligible.loc[eligible.image_id.isin(selected.image_id)],table.loc[table.fold==fold]
    assert len(tr)==len(selected)

    assert set(tr.group_strict).isdisjoint(set(va.group_strict))
    train_dl=loader(cfg,tr,True)
    train_eval_dl=loader(cfg,tr,False,t['micro_batch_size'])
    val_dl=loader(cfg,va,False,t['micro_batch_size'])
    model=build_model(cfg,prior=float(tr.usability.mean())).cuda()
    opt=torch.optim.AdamW(param_groups(model,t['weight_decay'],base_lr=t['lr']),lr=t['lr'])
    total=t['epochs']*len(train_dl)
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:lr_at(s,total,t['warmup']))
    scaler=torch.amp.GradScaler('cuda')
    torch.cuda.reset_peak_memory_stats()
    curves=[]
    val_ok=va.eval_ok.to_numpy()==1
    initial_encoder_weight=next(p for p in model.encoder.parameters() if p.requires_grad).detach().cpu().clone()
    print(f'fold{fold}: {len(tr)} train, {len(va)} validation, {int(val_ok.sum())} scoreable; parent 1024px cache built from original JPEGs',flush=True)
    for epoch in range(1,t['epochs']+1):
        progress={'experiment':ROOT.name,'stage':'training','fold':fold,'epoch':epoch,'epochs':t['epochs'],'wandb':'disabled'}
        (ROOT/'status.json').write_text(json.dumps(progress,indent=2)+'\n')
        model.train()
        epoch_start=time.monotonic()
        squared_error_sum=0.
        observed=0
        skipped=0
        for index,(x,y) in enumerate(train_dl,1):
            opt.zero_grad(set_to_none=True)
            batch_loss=backward_batch(model,x,y,torch.device('cuda'),True,t['micro_batch_size'],scaler,'fp16')
            if not math.isfinite(batch_loss): raise FloatingPointError('Non-finite training loss')
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1)
            old_scale=scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            did_skip=scaler.get_scale()<old_scale
            skipped+=int(did_skip)
            if not did_skip: scheduler.step()
            squared_error_sum+=batch_loss*len(y)
            observed+=len(y)
            if index==1 or index%t['progress_every']==0 or index==len(train_dl):
                print(f'fold{fold} epoch {epoch}/{t["epochs"]} batch {index}/{len(train_dl)} elapsed {time.monotonic()-epoch_start:.1f}s skipped {skipped}',flush=True)
        torch.cuda.synchronize()
        training_seconds=time.monotonic()-epoch_start
        # Actual training RMSE: all training rows, no augmentation, epoch-end
        # frozen model, no dropped final batch. Keep online optimizer-step loss separate.
        train_rmse=None
        train_eval_seconds=0.
        if epoch in cfg['report']['train_rmse_epochs']:
            train_p,train_eval_seconds=timed_predict(model,train_eval_dl)
            train_rmse=score(tr,train_p)
        val_p,val_eval_seconds=timed_predict(model,val_dl)
        row={'epoch':epoch,'train_rmse':train_rmse,
             'train_step_rmse':math.sqrt(squared_error_sum/observed),
             'train_step_n':observed,'train_eval_n':len(tr) if train_rmse is not None else 0,
             'val_rmse_all':score(va,val_p),'val_rmse_eval_ok':score(va,val_p,val_ok),
             'training_seconds':training_seconds,'train_eval_seconds':train_eval_seconds,
             'val_eval_seconds':val_eval_seconds,'epoch_wall_seconds':time.monotonic()-epoch_start,
             'skipped_updates':skipped,'loss_scale':scaler.get_scale(),
             'head_lr':max(scheduler.get_last_lr()),'encoder_lr':min(scheduler.get_last_lr()),
             'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated(),
             'peak_gpu_reserved_bytes':torch.cuda.max_memory_reserved()}
        curves.append(row)
        pd.DataFrame(curves).to_csv(ROOT/'logs'/f'fold{fold}_epochs.csv',index=False)
        print(json.dumps(row),flush=True)
    assert not torch.equal(initial_encoder_weight,next(p for p in model.encoder.parameters() if p.requires_grad).detach().cpu()),'Trainable encoder did not update'
    ck=ROOT/'checkpoints'/f'convnext1024_fold{fold}_seed42.pt'
    torch.save({'config':cfg,'state_dict':model.state_dict(),'fold':fold,'epoch':t['epochs']},ck)
    result=va[['image_id','usability','eval_ok','family','fold']].copy()
    result['pred']=val_p
    result.to_csv(ROOT/'predictions'/f'fold{fold}_val.csv',index=False)
    # Verify the reloaded checkpoint against actual held-out predictions, then
    # use that same image-only preprocessing for every test prediction.
    del model,opt,scaler,scheduler
    torch.cuda.empty_cache()
    restored,saved_cfg=load_checkpoint(ck)
    assert saved_cfg==cfg
    restored=restored.cuda().eval()
    sample_dl=loader(cfg,va.iloc[:8],False,t['micro_batch_size'])
    check,_=timed_predict(restored,sample_dl)
    np.testing.assert_array_equal(check,val_p[:8])
    test=pd.read_csv(Path(cfg['data']['raw'])/'sample_submission.csv')[['image_id']]
    dl=DataLoader(dataset(cfg,test,'test',False),batch_size=t['micro_batch_size'],num_workers=t['num_workers'],pin_memory=True)
    test_p,test_seconds=timed_predict(restored,dl)
    assert np.isfinite(test_p).all() and ((0<=test_p)&(test_p<=1)).all()
    test['pred']=test_p
    test.to_csv(ROOT/'predictions'/f'fold{fold}_test.csv',index=False)
    summary={'fold':fold,'epoch':t['epochs'],'train_n':len(tr),'val_n':len(va),'val_eval_ok_n':int(val_ok.sum()),
             'val_rmse_all':score(va,val_p),'val_rmse_eval_ok':score(va,val_p,val_ok),
             'train_rmse':curves[-1]['train_rmse'],
             'training_seconds':sum(r['training_seconds'] for r in curves),
             'train_eval_seconds':sum(r['train_eval_seconds'] for r in curves),
             'val_eval_seconds':sum(r['val_eval_seconds'] for r in curves),
             'test_seconds':test_seconds,'wall_seconds':time.monotonic()-start,
             'peak_gpu_allocated_bytes':torch.cuda.max_memory_allocated(),
             'peak_gpu_reserved_bytes':torch.cuda.max_memory_reserved(),
             'skipped_updates_total':sum(r['skipped_updates'] for r in curves),
             'checkpoint_reload':'exact predictions on first 8 held-out images','trainable_encoder_updated':True,
             'raw_image_source':str(Path(cfg['data']['raw']).resolve()),'cache_images_used':True,'cache_size':1024}
    (ROOT/'logs'/f'fold{fold}_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fold',type=int,required=True,choices=range(4))
    args=p.parse_args()
    train(args.fold)
