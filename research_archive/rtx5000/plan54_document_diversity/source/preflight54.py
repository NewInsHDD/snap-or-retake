from pathlib import Path
import os,json,hashlib,yaml
import numpy as np,pandas as pd,torch
from src.config import seed_everything
from src.data import assign_folds,cache_path
from src.model import build_model
from src.optim import param_groups
ROOT=Path(os.environ['EXPERIMENT_DIR']);STORE=ROOT.parent.parent
def main():
    source=next(ROOT.parent.glob('*plan38_*'))
    parent=yaml.safe_load((source/'config.yaml').read_text())
    table=pd.read_csv(STORE/'data/raw/train.csv');table['fold']=assign_folds(table,'group_strict',4)
    validation=table[table.fold==0]
    baseline=pd.read_csv(source/'predictions/fold0_val.csv')
    assert set(baseline.image_id)==set(validation.image_id) and len(baseline)==380
    expected=table.set_index('image_id').loc[baseline.image_id]
    np.testing.assert_allclose(baseline.usability,expected.usability,atol=1e-7,rtol=0)
    assert (baseline.fold==0).all()
    baseline.to_csv(ROOT/'inputs/full_baseline_fold0_predictions.csv',index=False)
    (ROOT/'inputs/full_baseline_config.yaml').write_bytes((source/'config.yaml').read_bytes())
    (ROOT/'inputs/full_baseline_curve.csv').write_bytes((source/'logs/fold0_epochs.csv').read_bytes())
    sizes=[];strata=[];details={}
    selection=json.loads((ROOT/'selection.json').read_text())
    for name,pages in [('half_pages',25),('all_pages_matched_images',50)]:
        path=ROOT/name;cfg=yaml.safe_load((path/'config.yaml').read_text())
        for key in ['model','data','train','seed','report','split']:assert cfg[key]==parent[key],key
        ids=pd.read_csv(path/'selected_ids.csv');assert ids.image_id.is_unique
        rows=table.set_index('image_id').loc[ids.image_id].reset_index()
        assert rows.page_id.nunique()==pages and (rows.fold!=0).all()
        assert set(rows.group_strict).isdisjoint(validation.group_strict)
        assert not set(rows.image_id)&set(validation.image_id)
        sizes.append(len(rows))
        rows['bin']=np.minimum((rows.usability*selection['usability_strata_bins']).astype(int),selection['usability_strata_bins']-1)
        strata.append(rows.groupby(['family','bin']).size())
        for i in rows.image_id:assert cache_path(cfg,'train',i).is_file()
        details[name]=dict(images=len(rows),pages=pages,steps_per_epoch=len(rows)//32,
            training_prior_mean=float(rows.usability.mean()),ids_sha256=hashlib.sha256((path/'selected_ids.csv').read_bytes()).hexdigest())
    assert sizes[0]==sizes[1]==733
    pd.testing.assert_series_equal(strata[0],strata[1])
    seed_everything(42);model=build_model(parent)
    assert all(p.requires_grad for p in model.encoder.parameters())
    initial=torch.load(STORE/'.cache/torch/hub/checkpoints/convnext_tiny-983f1562.pth',map_location='cpu',weights_only=True)
    for k,v in model.encoder['features'].state_dict().items():assert torch.equal(v,initial['features.'+k])
    groups=param_groups(model,.01,.0003);assert set(g['lr'] for g in groups)=={.0003}
    assert set(g['weight_decay'] for g in groups)=={0,.01}
    quartiles=pd.read_csv(ROOT/'inputs/fixed_validation_unfamiliarity_quartiles.csv')
    assert set(quartiles.image_id)==set(validation.image_id) and quartiles.within_fold_unfamiliarity_quartile.between(1,4).all()
    quartiles[['image_id','fold','mean_five_distance','nearest_distance','within_fold_unfamiliarity_quartile']].to_csv(ROOT/'inputs/fixed_validation_unfamiliarity_quartiles.csv',index=False)
    out=dict(passed=True,official_validation_images=380,reduced_images_each=733,all_settings_match_parent=True,
        initialization='fresh verified ImageNet V1 features, new head as parent',reduced_updates_each=264,
        joint_family_usability_bin_counts_identical=True,arms=details)
    (ROOT/'preflight.json').write_text(json.dumps(out,indent=2));print(out,flush=True)
if __name__=='__main__':main()
