from pathlib import Path
import json
import numpy as np,pandas as pd
def report(root):
    store=root.parent.parent
    truth=pd.read_csv(store/'data/raw/train.csv').set_index('image_id')
    outputs={}
    for variant in ['control','pseudo_weight02']:
        p=root/variant
        f=pd.read_csv(p/'predictions/fold2_val.csv').set_index('image_id')
        assert f.index.is_unique and len(f)==526 and (f.fold==2).all() and (f.eval_ok==1).all()
        np.testing.assert_allclose(f.usability,truth.loc[f.index].usability,atol=1e-7,rtol=0)
        outputs[variant]=f
    assert set(outputs['control'].index)==set(outputs['pseudo_weight02'].index)
    ids=outputs['control'].index;y=outputs['control'].usability.to_numpy()
    refs={}
    for n in [34,36,38]:
        p=next(root.parent.glob(f'*plan{n}_*'))
        f=pd.read_csv(p/'predictions/fold2_val.csv').set_index('image_id')
        assert set(f.index)==set(ids)
        refs[n]=f.loc[ids,'pred'].to_numpy()
    base=.2*refs[34]+.5*refs[36]+.3*refs[38]
    policies={'exp38_parent':refs[38],'reference_blend':base}
    for name,f in outputs.items():
        p=f.loc[ids,'pred'].to_numpy()
        policies[name]=p
        policies[name+'_replace_exp38']=.2*refs[34]+.5*refs[36]+.3*p
        policies[name+'_add50']=.5*base+.5*p
    scores=[];paired=outputs['control'][['usability','eval_ok','family','fold']].copy()
    for name,p in policies.items():
        error=p-y
        scores.append(dict(model=name,n=len(y),fold=2,rmse=float(np.sqrt((error**2).mean())),signed_bias=float(error.mean())))
        paired[name]=p
    pd.DataFrame(scores).to_csv(root/'comparison.csv',index=False)
    paired.to_csv(root/'comparison_val.csv')
    s={r['model']:r['rmse'] for r in scores}
    result=dict(fold=2,control_rmse=s['control'],pseudo_rmse=s['pseudo_weight02'],
                candidate_minus_control=s['pseudo_weight02']-s['control'],
                parent_exp38_rmse=s['exp38_parent'],reference_blend_rmse=s['reference_blend'],
                scope='One held-out fold pilot; no full OOF estimate')
    (root/'results.json').write_text(json.dumps(result,indent=2))
    (root/'summary.txt').write_text(
        'Fold 2 pseudo-label pilot. Student is fully fine-tuned ImageNet ConvNeXt-Tiny 1024, initialized from pretrained weights in both runs. '
        'Teacher uses only fold-2 checkpoints from Exp36 (50%), Exp38 (30%) and Exp34 (20%), so its training labels exclude student validation fold2. '
        'Each run retains 41 labeled optimizer updates/epoch, effective labeled batch32, microbatch2 and the parent 12-epoch cosine schedule. '
        'The candidate visits all 1628 pseudo-labeled test photos once per epoch in 41 batches of up to40. '
        'Objective=(sum real squared error +0.2 sum pseudo squared error)/32. This retains the real-data loss scale and weights each pseudo photo at0.2. '
        'The control uses the same labeled batches and seed with no pseudo-label gradient. Pseudo examples add compute per optimizer update. '
        'Training RMSE at epochs6 and12 measures only real-labeled training photos. Pseudo-step RMSE measures agreement with teacher estimates, not measured OCR accuracy. '
        'Validation is on526 held-out fold2 photos; no all-data teacher is used. Final test predictions come from a single fold model and do not form a four-fold submission. '
        'Review this pilot before training additional folds.\n'+json.dumps(result,indent=2))
    return result
