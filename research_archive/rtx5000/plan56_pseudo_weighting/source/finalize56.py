"""Checkpoint-only export/recovery; never resume or change training."""
import os,json,time
from pathlib import Path
import torch,numpy as np,pandas as pd
from torch.utils.data import DataLoader
from src.config import load_config,seed_everything
from src.model import load_checkpoint
from src.data import Photos,cache_path
from src.evaluate import predict
from train_fold import loader,timed_predict

def finalize(root):
    root=Path(root);started=time.monotonic();cfg=load_config(root/'config.yaml');seed_everything(cfg['seed'])
    fold=cfg['pseudo_label']['fold'];pilot=root.parent.parent
    ck=root/f'checkpoints/convnext_pseudo_fold{fold}_seed42.pt'
    va=pd.read_csv(pilot/f'inputs/fold{fold}_validation_ids.csv')
    saved=pd.read_csv(root/f'predictions/fold{fold}_val.csv').set_index('image_id')
    assert set(saved.index)==set(va.image_id)
    expected=saved.loc[va.image_id,'pred'].to_numpy(np.float32)
    curves=pd.read_csv(root/f'logs/fold{fold}_epochs.csv')
    assert list(curves.epoch)==list(range(1,13)) and curves.skipped_updates.sum()==0
    model,saved_cfg=load_checkpoint(ck);assert saved_cfg==cfg
    model=model.cuda().eval();assert not model.training
    check,_=timed_predict(model,loader(cfg,va.iloc[:8],False,2))
    np.testing.assert_array_equal(check,expected[:8])
    single,_=timed_predict(model,loader(cfg,va.iloc[:8],False,1))
    half_delta=float(np.max(np.abs(single-check)))
    np.testing.assert_allclose(single,check,rtol=0,atol=5e-4)
    fp32_batch=predict(model,loader(cfg,va.iloc[:8],False,2),amp=False,precision='fp32')
    fp32_single=predict(model,loader(cfg,va.iloc[:8],False,1),amp=False,precision='fp32')
    full_delta=float(np.max(np.abs(fp32_batch-fp32_single)))
    np.testing.assert_allclose(fp32_single,fp32_batch,rtol=0,atol=2e-5)
    verification=dict(checkpoint_reload_batch2='exact',fp16_batch1_vs2_max_difference=half_delta,fp16_absolute_tolerance=5e-4,fp32_batch1_vs2_max_difference=full_delta,fp32_absolute_tolerance=2e-5,final_test_batch_size=1)
    (root/'checkpoint_verification.json').write_text(json.dumps(verification,indent=2));print(verification,flush=True)
    sample=pd.read_csv(Path(cfg['data']['raw'])/'sample_submission.csv')[['image_id']]
    ds=Photos([cache_path(cfg,'test',i) for i in sample.image_id],size=1024,augment=False)
    test_pred,_=timed_predict(model,DataLoader(ds,batch_size=1,num_workers=2,pin_memory=True))
    assert len(test_pred)==1628 and np.isfinite(test_pred).all() and ((0<=test_pred)&(test_pred<=1)).all()
    sample['pred']=test_pred;sample.to_csv(root/f'predictions/fold{fold}_test.csv',index=False)
    last=curves.iloc[-1]
    result=dict(stage='complete',fold=fold,pseudo_weight=cfg['pseudo_label']['weight'],val_rmse=float(last.val_rmse_eval_ok),
        training_epochs_seconds=float(curves.seconds.sum()),finalization_seconds=time.monotonic()-started,
        checkpoint_reload=verification,peak_gpu_bytes=int(curves.peak_gpu_allocated_bytes.max()),
        supervised_contribution=float(last.supervised_contribution_mean),pseudo_contribution=float(last.pseudo_contribution_mean),
        real_training_rows=len(pd.read_csv(pilot/f'inputs/fold{fold}_real_training_ids.csv')),pseudo_training_rows=len(sample),skipped_updates_total=0)
    (root/'results.json').write_text(json.dumps(result,indent=2));(root/'status.json').write_text(json.dumps(result,indent=2));print(result,flush=True)
if __name__=='__main__':finalize(os.environ['EXPERIMENT_DIR'])
