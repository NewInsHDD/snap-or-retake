from pathlib import Path
import json
import numpy as np,pandas as pd
def report(root):
    truth=pd.read_csv(root/'inputs/official_validation_metadata.csv').set_index('image_id')
    quartiles=pd.read_csv(root/'inputs/fixed_validation_unfamiliarity_quartiles.csv').set_index('image_id')
    frames={'full_baseline':pd.read_csv(root/'inputs/full_baseline_fold0_predictions.csv').set_index('image_id')}
    for name in ['half_pages','all_pages_matched_images']:
        f=pd.read_csv(root/name/'predictions/fold0_val.csv').set_index('image_id')
        assert f.index.is_unique and set(f.index)==set(truth.index)
        frames[name]=f
        log=pd.read_csv(root/name/'logs/fold0_epochs.csv')
        assert log.epoch.tolist()==list(range(1,13))
        assert int(log.skipped_updates.sum())==0,'Optimizer-update control violated by skipped steps'
    summaries=[];groups=[];paired=truth.copy()
    for name,frame in frames.items():
        frame=frame.loc[truth.index]
        np.testing.assert_allclose(frame.usability,truth.usability,atol=1e-7,rtol=0)
        assert np.array_equal(frame.eval_ok,truth.eval_ok) and (frame.fold==0).all()
        error=frame.pred-truth.usability
        paired[name]=frame.pred
        scored=truth.eval_ok==1
        def metrics(mask):
            e=error[mask]
            return dict(n=int(mask.sum()),rmse=float(np.sqrt((e**2).mean())) if len(e) else None,signed_bias=float(e.mean()) if len(e) else None)
        selection=pd.read_csv(root/'inputs/selection_summary.csv')
        record=selection.set_index('arm').loc[name]
        summaries.append(dict(arm=name,pages=int(record.pages),training_images=int(record.images),updates_per_epoch=int(record.images)//32,total_updates=12*(int(record.images)//32),**metrics(scored)))
        for family in ['prose','receipt','sparse','table','twocol']:
            groups.append(dict(arm=name,group_type='document_family',group=family,**metrics(scored&(truth.family==family))))
        for i in range(5):
            mask=scored&(truth.usability>=i/5)&((truth.usability<(i+1)/5) if i<4 else (truth.usability<=1))
            groups.append(dict(arm=name,group_type='usability_range',group=f'[{i/5:.1f},{(i+1)/5:.1f}'+(']' if i==4 else ')'),**metrics(mask)))
        q=quartiles.loc[truth.index,'within_fold_unfamiliarity_quartile']
        for k in range(1,5):groups.append(dict(arm=name,group_type='fixed_unfamiliarity_quartile',group=str(k),**metrics(scored&(q==k))))
    paired['fixed_unfamiliarity_quartile']=quartiles.loc[truth.index,'within_fold_unfamiliarity_quartile']
    paired.to_csv(root/'predictions/comparison_val.csv')
    pd.DataFrame(summaries).to_csv(root/'comparison.csv',index=False)
    pd.DataFrame(groups).to_csv(root/'subgroup_scores.csv',index=False)
    scores={r['arm']:r['rmse'] for r in summaries}
    result=dict(fold=0,scores=scores,all_pages_minus_half_pages_rmse=scores['all_pages_matched_images']-scores['half_pages'],
        controlled_reduced_updates_each=264,full_baseline_updates=540,validation_n=380,
        interpretation='One selection seed and one held-out fold. The reduced-data comparison controls photo count and optimizer updates. The full baseline comparison also changes optimizer opportunities.')
    (root/'results.json').write_text(json.dumps(result,indent=2))
    (root/'summary.txt').write_text(
        'Fold0 page-diversity pilot. Both reduced runs start from ImageNet V1 and use the fully fine-tuned ConvNeXt1024 recipe, 12 epochs, LR0.0003, weight decay0.01, batch32/micro2, identical augmentations and last-epoch policy. '
        'Half-pages arm contains733 photos from25 pages, and all-pages arm733 photos from50 pages. The50% page subset was chosen with fixed seed42 using training-only family/target balance among2000 candidates. Photograph selection uses seed43 and exact family-by-usability-decile counts matched to the half-pages arm, with every page represented. Selected IDs and metadata are exported. '
        'Both have22 updates/epoch and264 total updates; skipped updates were checked to be zero. The original full training baseline has1461 photos from50 pages and540 total updates. A full-versus-reduced comparison therefore includes both image count and update-count effects. '
        'Data-dependent head-bias initialization follows the parent training-target mean in each subset; its value is recorded. '
        'Official validation IDs, labels and fold assignment stay fixed. Common unfamiliarity quartiles come from the full training-portion feature audit, so every arm is compared on identical validation subgroups. '
        'Real training RMSE is evaluated at epochs6 and12; validation every epoch. Successful old checkpoints remain separate from this experiment.\n'+json.dumps(result,indent=2))
    return result
