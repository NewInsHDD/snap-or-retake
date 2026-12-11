"""Held-out comparisons only; no test labels, no inference adaptation."""
from pathlib import Path
import json,zipfile,hashlib
import numpy as np,pandas as pd
VARIANTS=['weight02','weight05','weight10']
def rmse(y,p):return float(np.sqrt(np.mean((np.asarray(p)-np.asarray(y))**2)))
def report(root):
    root=Path(root);audit=pd.read_csv(root/'inputs/unfamiliarity_per_validation_photo.csv')
    allrows=[];summary=[];sub=[];ensemble=[]
    for fold in range(4):
        refs={n:pd.read_csv(root/f'inputs/exp{n}/fold{fold}_val.csv').set_index('image_id') for n in [32,34,36,38]}
        f=refs[38].copy();f['ordinary']=f['pred'];f=f.drop(columns='pred')
        for n in [32,34,36]:f[f'exp{n}']=refs[n].loc[f.index,'pred']
        f['parent52_reference']=.5*f.exp36+.3*f.ordinary+.2*f.exp34
        f['strongest_local_oof_reference']=.25*f.exp36+.5*f.ordinary+.15*f.exp32+.1*f.exp34
        cols=['ordinary']
        for variant in VARIANTS:
            path=root/variant/f'fold{fold}/predictions/fold{fold}_val.csv'
            if path.exists():
                values=pd.read_csv(path).set_index('image_id');assert set(values.index)==set(f.index)
                np.testing.assert_allclose(values.loc[f.index,'usability'],f.usability,rtol=0,atol=1e-7)
                f[variant]=values.loc[f.index,'pred'];cols.append(variant)
        f=f.reset_index().merge(audit[['image_id','within_fold_unfamiliarity_quartile']],on='image_id',validate='one_to_one')
        f['usability_range']=pd.cut(f.usability,[0,.2,.4,.6,.8,1],include_lowest=True).astype(str)
        allrows.append(f)
        for model in cols:
            for scope,g in [('all',f),('eval_ok',f[f.eval_ok==1])]:
                summary.append(dict(fold=fold,model=model,scope=scope,n=len(g),rmse=rmse(g.usability,g[model]),bias=float((g[model]-g.usability).mean())))
            good=f[f.eval_ok==1]
            for col in ['family','usability_range','within_fold_unfamiliarity_quartile']:
                for key,g in good.groupby(col,observed=True):sub.append(dict(fold=fold,model=model,group=col,value=str(key),n=len(g),rmse=rmse(g.usability,g[model]),bias=float((g[model]-g.usability).mean())))
            for ref in ['parent52_reference','strongest_local_oof_reference']:
                policies={'reference':good[ref],'add20':.8*good[ref]+.2*good[model]}
                scale=.3 if ref=='parent52_reference' else .5
                policies['replace_exp38']=good[ref]+scale*(good[model]-good.ordinary)
                for policy,pred in policies.items():ensemble.append(dict(fold=fold,model=model,reference=ref,policy=policy,n=len(good),rmse=rmse(good.usability,pred),bias=float((pred-good.usability).mean())))
    merged=pd.concat(allrows,ignore_index=True);merged.to_csv(root/'validation_predictions_comparison.csv',index=False)
    # Pooled summaries use only the completed folds for each candidate and matching controls.
    for model in VARIANTS:
        folds=sorted(merged.loc[merged[model].notna(),'fold'].unique()) if model in merged else []
        if not folds:continue
        g=merged[merged.fold.isin(folds)&(merged.eval_ok==1)]
        label='all_four' if len(folds)==4 else 'completed_'+','.join(map(str,folds))
        for name in ['ordinary',model]:
            summary.append(dict(fold=label,model=name,scope='eval_ok',n=len(g),rmse=rmse(g.usability,g[name]),bias=float((g[name]-g.usability).mean())))
            for col in ['family','usability_range','within_fold_unfamiliarity_quartile']:
                for key,h in g.groupby(col,observed=True):sub.append(dict(fold=label,model=name,group=col,value=str(key),n=len(h),rmse=rmse(h.usability,h[name]),bias=float((h[name]-h.usability).mean())))
        merged.loc[merged.fold.isin(folds),['image_id','fold','usability','eval_ok','family',model]].rename(columns={model:'pred'}).to_csv(root/model/'oof_completed_folds.csv',index=False)
    pd.DataFrame(summary).to_csv(root/'comparison.csv',index=False);pd.DataFrame(sub).to_csv(root/'subgroup_scores.csv',index=False);pd.DataFrame(ensemble).to_csv(root/'ensemble_contributions.csv',index=False)
    # Test predictions are preserved and averaged only for completed fold sets.
    for model in VARIANTS:
        paths=sorted((root/model).glob('fold*/predictions/fold*_test.csv'))
        if not paths:continue
        frames=[pd.read_csv(p).set_index('image_id') for p in paths];ids=frames[0].index
        assert all(set(f.index)==set(ids) for f in frames)
        out=pd.DataFrame({'image_id':ids,'pred':np.mean([f.loc[ids,'pred'] for f in frames],axis=0)})
        out.to_csv(root/model/f'test_mean_{len(paths)}folds.csv',index=False)
        if len(paths)==4:out.rename(columns={'pred':'usability'}).to_csv(root/model/'submission.csv',index=False)
    text='Experiment56: strict-fold pseudo-label weight comparison, parent Exp52. Separate mean(real squared error) + weight*mean(pseudo squared error). Original Exp52 used pseudo SSE/real batch size, so the normalized0.2 control is rerun. Ordinary controls reuse matching Exp38 final checkpoints/predictions; original52 historical outputs included separately. Training RMSE is in-sample, validation RMSE uses untouched official folds and eval_ok=1 unless marked all. Pseudo loss measures agreement with teacher estimates, not measured usability. Unfamiliarity quartiles are fixed from the584-feature audit. Teacher36/38/34 weights50/30/20 are fold-specific; no all-data teacher. Strongest available fixed local OOF reference is25%36+50%38+15%32+10%34; public0.12481 teacher from other workspace is unavailable. Ensemble comparisons are validation-only exploratory results, not public scores. Test inference uses frozen checkpoint, batch1, no network and no other photograph. Confidence variant is prepared, not launched; all1628 photos retained. Teacher agreement cannot detect shared teacher errors. New model weights remain on HDD and are listed with hashes in checkpoint_manifest.json; analysis ZIP contains results, configurations, code and predictions. Partial fold results are not full OOF. Full-four-fold results after choosing a weight on folds0/2 are adaptive exploratory results. Existing checkpoints/submissions unchanged.\n\n'
    text+=pd.DataFrame(summary).to_string(index=False)+'\n'
    if (root/'extension_decision.json').exists():text+='\n'+(root/'extension_decision.json').read_text()
    (root/'summary.txt').write_text(text)
    result={'comparison':summary,'confidence_status':'prepared_not_run'};(root/'results.json').write_text(json.dumps(result,indent=2))
    return merged

def decide(root):
    f=report(root);g=f[(f.fold.isin([0,2]))&(f.eval_ok==1)]
    base=rmse(g.usability,g.ordinary);control=rmse(g.usability,g.weight02)
    ref=g.strongest_local_oof_reference;control_blend=rmse(g.usability,.8*ref+.2*g.weight02);ref_score=rmse(g.usability,ref)
    candidates=[]
    for name in ['weight05','weight10']:
        standalone=rmse(g.usability,g[name]);blend=rmse(g.usability,.8*ref+.2*g[name])
        worst=max(rmse(h.usability,h[name])-rmse(h.usability,h.weight02) for _,h in g.groupby('fold'))
        promising=worst<=.002 and ((standalone<min(base,control)-.0005) or (blend<min(ref_score,control_blend)-.0002))
        candidates.append(dict(variant=name,standalone_rmse=standalone,addition20_rmse=blend,worst_fold_vs02=worst,promising=promising))
    eligible=[c for c in candidates if c['promising']]
    chosen=min(eligible,key=lambda c:c['addition20_rmse'])['variant'] if eligible else None
    result=dict(selected=chosen,candidates=candidates,ordinary_rmse=base,weight02_rmse=control,reference_rmse=ref_score,
        rule='Extend best add20 ensemble candidate among weights0.5/1.0 if no pilot fold degrades >0.002 vs weight0.2 AND either pooled standalone improves both ordinary and0.2 by0.0005 OR fixed20% ensemble addition improves reference and0.2 addition by0.0002. Extend selected higher weight and normalized0.2 control to folds1/3.')
    (root/'extension_decision.json').write_text(json.dumps(result,indent=2));return chosen

def archive(root):
    report(root)
    manifest_path=root/'checkpoint_manifest.json'
    manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for path in root.glob('*/fold*/checkpoints/*.pt'):
        key=str(path.relative_to(root))
        if key not in manifest:manifest[key]={'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'storage_path':str(path)}
    manifest_path.write_text(json.dumps(manifest,indent=2))
    files=[f for f in root.rglob('*') if f.is_file() and f.suffix in ['.py','.csv','.json','.yaml','.yml','.log','.txt'] and '__pycache__' not in f.parts]
    (root/'export_sha256.json').write_text(json.dumps({str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files if f.name!='export_sha256.json'},indent=2))
    with zipfile.ZipFile(root/'analysis.tmp.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in files:
            if f.name!='export_sha256.json':z.write(f,f.relative_to(root))
        z.write(root/'export_sha256.json','export_sha256.json')
    (root/'analysis.tmp.zip').replace(root/'analysis.zip')
