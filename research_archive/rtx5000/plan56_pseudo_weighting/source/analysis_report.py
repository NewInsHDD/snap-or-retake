"""Independent OOF verification and requested error/ensemble diagnostics."""
from pathlib import Path
import json
import os
import numpy as np
import pandas as pd
from src.data import assign_folds
from src.config import load_config

ROOT=Path(os.environ['EXPERIMENT_DIR'])
STORE=ROOT.parent.parent

def metrics(rows,column='pred'):
    error=rows[column].to_numpy()-rows.usability.to_numpy()
    return {'n':len(rows),'rmse':float(np.sqrt(np.mean(error**2))),'signed_bias':float(np.mean(error))}

def aligned_predictions(path_or_paths,truth):
    paths=path_or_paths if isinstance(path_or_paths,list) else [path_or_paths]
    frame=pd.concat([pd.read_csv(p) for p in paths]).set_index('image_id')
    assert frame.index.is_unique and set(frame.index)==set(truth.index)
    frame=frame.loc[truth.index]
    np.testing.assert_allclose(frame.usability,truth.usability,rtol=0,atol=1e-7)
    if 'eval_ok' in frame: assert (frame.eval_ok==truth.eval_ok).all()
    assert np.isfinite(frame.pred).all() and frame.pred.between(0,1).all()
    return frame

def report():
    cfg=load_config(ROOT/'config.yaml')
    truth=pd.read_csv(Path(cfg['data']['raw'])/'train.csv').set_index('image_id')
    truth['fold']=assign_folds(truth,cfg['split']['column'],4)
    parts=[]
    summaries=[]
    for fold in range(4):
        frame=pd.read_csv(ROOT/'predictions'/f'fold{fold}_val.csv').set_index('image_id')
        expected=truth.loc[truth.fold==fold]
        assert frame.index.is_unique and set(frame.index)==set(expected.index)
        frame=frame.loc[expected.index]
        np.testing.assert_allclose(frame.usability,expected.usability,rtol=0,atol=1e-7)
        assert (frame.eval_ok==expected.eval_ok).all() and (frame.family==expected.family).all()
        assert (frame.fold==fold).all() and np.isfinite(frame.pred).all() and frame.pred.between(0,1).all()
        logs=pd.read_csv(ROOT/'logs'/f'fold{fold}_epochs.csv')
        assert logs.epoch.tolist()==list(range(1,13))
        assert {'train_rmse','val_rmse_all','val_rmse_eval_ok'}<=set(logs)
        parts.append(frame)
        summaries.append(json.loads((ROOT/'logs'/f'fold{fold}_summary.json').read_text()))
    oof=pd.concat(parts).loc[truth.index]
    assert len(oof)==1841 and oof.index.is_unique and (oof.eval_ok==1).sum()==1794
    oof['error']=oof.pred-oof.usability
    oof['squared_error']=oof.error**2
    oof.to_csv(ROOT/'predictions/oof.csv')
    control_paths=sorted((STORE/'models/convnext_tiny_tail1024_control_20261202').glob('*_val.csv'))
    control=aligned_predictions(control_paths,truth)
    comparison=oof[['usability','eval_ok','family','fold','pred']].rename(columns={'pred':'candidate'})
    comparison['original_convnext']=control.pred
    dino_path=STORE/'exploratory/20261203_plan18_dinov2/predictions/oof.csv'
    components={'original_convnext':comparison.original_convnext,'candidate':comparison.candidate}
    policies={'original_convnext':{'original_convnext':1},'candidate':{'candidate':1},
              'add_candidate_to_original_convnext':{'original_convnext':.5,'candidate':.5}}
    if dino_path.is_file():
        dino=aligned_predictions(dino_path,truth)
        comparison['dino_frozen']=dino.pred
        components['dino_frozen']=dino.pred
        policies.update({'reference_dino_original':{'dino_frozen':.5,'original_convnext':.5},
                         'replace_original_with_candidate':{'dino_frozen':.5,'candidate':.5},
                         'add_candidate_to_dino_original':{'dino_frozen':1/3,'original_convnext':1/3,'candidate':1/3}})
    ensembles=[]
    for name,weights in policies.items():
        if name not in comparison:
            comparison[name]=sum(components[c]*w for c,w in weights.items())
        frame=comparison.loc[comparison.eval_ok==1]
        row={'policy':name,'weights':json.dumps(weights),**metrics(frame,name)}
        for fold in range(4): row[f'fold{fold}_rmse']=metrics(frame.loc[frame.fold==fold],name)['rmse']
        ensembles.append(row)
    pd.DataFrame(ensembles).to_csv(ROOT/'predictions/ensemble_scores.csv',index=False)
    comparison.to_csv(ROOT/'predictions/comparison_oof.csv')
    families=[]
    ranges=[]
    edges=cfg['report']['target_bin_edges']
    for population,frame in [('all',comparison),('eval_ok',comparison.loc[comparison.eval_ok==1])]:
        for model in ['candidate','original_convnext']:
            for family,rows in frame.groupby('family'):
                families.append({'population':population,'model':model,'family':family,**metrics(rows,model)})
            for i,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
                mask=(frame.usability>=lo)&((frame.usability<=hi) if i==len(edges)-2 else (frame.usability<hi))
                rows=frame.loc[mask]
                ranges.append({'population':population,'model':model,'lower':lo,'upper':hi,'upper_inclusive':i==len(edges)-2,**metrics(rows,model)} if len(rows) else {'population':population,'model':model,'lower':lo,'upper':hi,'n':0})
    pd.DataFrame(families).to_csv(ROOT/'predictions/family.csv',index=False)
    pd.DataFrame(ranges).to_csv(ROOT/'predictions/target_ranges.csv',index=False)
    ids=[Path(line.strip()).stem for line in (ROOT/'inputs/photo_audit_ids.txt').read_text().splitlines() if line.strip()]
    assert len(ids)==len(set(ids))==178
    assert set(ids)<=set(comparison.index)
    diagnostics=comparison.loc[ids].copy()
    for model in ['candidate','original_convnext']:
        diagnostics[model+'_error']=diagnostics[model]-diagnostics.usability
        diagnostics[model+'_squared_error']=diagnostics[model+'_error']**2
    diagnostics['squared_error_change_vs_original']=diagnostics.candidate_squared_error-diagnostics.original_convnext_squared_error
    diagnostics.to_csv(ROOT/'predictions/diagnostic178_errors.csv')
    diagnostic_summary={}
    for population,frame in [('all',diagnostics),('eval_ok',diagnostics.loc[diagnostics.eval_ok==1])]:
        diagnostic_summary[population]={name:metrics(frame,name) for name in ['candidate','original_convnext']}
    (ROOT/'predictions/diagnostic178_summary.json').write_text(json.dumps(diagnostic_summary,indent=2)+'\n')
    sample=pd.read_csv(Path(cfg['data']['raw'])/'sample_submission.csv')[['image_id']]
    test_parts=[]
    for fold in range(4):
        part=pd.read_csv(ROOT/'predictions'/f'fold{fold}_test.csv')
        assert part.image_id.is_unique and part.image_id.tolist()==sample.image_id.tolist()
        assert np.isfinite(part.pred).all() and part.pred.between(0,1).all()
        test_parts.append(part.pred.to_numpy())
    test=sample.copy()
    test['pred']=np.mean(test_parts,axis=0)
    test.to_csv(ROOT/'predictions/test_predictions.csv',index=False)
    submission=sample.copy()
    submission['usability']=test.pred.round(5)
    submission.to_csv(ROOT/'predictions/submission.csv',index=False)
    test_components={'candidate':test.pred.to_numpy()}
    for name,path in [('original_convnext',STORE/'submissions/convnext_tiny_tail1024_control_20261202_folds.csv'),
                      ('dino_frozen',STORE/'exploratory/20261203_plan18_dinov2/predictions/submission.csv')]:
        if path.is_file():
            part=pd.read_csv(path).set_index('image_id')
            assert part.index.is_unique and set(part.index)==set(sample.image_id)
            test_components[name]=part.loc[sample.image_id,'usability'].to_numpy()
    for name,weights in policies.items():
        if all(c in test_components for c in weights):
            part=sample.copy()
            part['usability']=sum(test_components[c]*w for c,w in weights.items()).clip(0,1).round(5)
            part.to_csv(ROOT/'predictions'/f'ensemble_{name}_test.csv',index=False)
    valid=comparison.loc[comparison.eval_ok==1]
    corr=float(np.corrcoef(valid.candidate-valid.usability,valid.original_convnext-valid.usability)[0,1])
    results={'all_image_oof':metrics(oof),'eval_ok_oof':metrics(oof.loc[oof.eval_ok==1]),
             'per_fold':summaries,'residual_correlation_with_original_convnext':corr,
             'diagnostic_178':diagnostic_summary,'ensembles':ensembles,
             'historical_three_model_ensemble':'unavailable: ResNet/EfficientNet OOF/test files were not provided; replacement/addition scores above use explicitly named local components',
             'summed_training_seconds':sum(s['training_seconds'] for s in summaries),
             'summed_fold_wall_seconds':sum(s['wall_seconds'] for s in summaries),
             'peak_gpu_allocated_bytes':max(s['peak_gpu_allocated_bytes'] for s in summaries),
             'peak_gpu_reserved_bytes':max(s['peak_gpu_reserved_bytes'] for s in summaries),
             'skipped_updates_total':sum(s['skipped_updates_total'] for s in summaries),
             'experiment_number':cfg['experiment_number'],'design':cfg['description'],
             'test_ensemble_precision':'Previously saved original/DINO test CSVs rounded to 5 decimals; candidate test predictions are also retained unrounded.'}
    (ROOT/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    return results
