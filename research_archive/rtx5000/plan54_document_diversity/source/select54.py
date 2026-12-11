"""Fixed training-only page and photograph selection for fold0."""
from pathlib import Path
import os,json,hashlib
import numpy as np,pandas as pd,yaml
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.stats import ks_2samp,wasserstein_distance
from scipy.sparse import csr_matrix
from src.data import assign_folds
ROOT=Path(os.environ['EXPERIMENT_DIR']);STORE=ROOT.parent.parent
def main():
    train=pd.read_csv(STORE/'data/raw/train.csv')
    train['fold']=assign_folds(train,'group_strict',4)
    eligible=train[train.fold!=0].copy()
    validation=train[train.fold==0].copy()
    assert eligible.page_id.nunique()==50 and len(eligible)==1461 and len(validation)==380
    assert eligible.groupby('page_id').family.nunique().max()==1
    page_family=eligible.groupby('page_id').family.first()
    family_pages={f:page_family.index[page_family==f].to_numpy() for f in sorted(page_family.unique())}
    assert all(len(v)%2==0 for v in family_pages.values())
    bins=np.minimum((eligible.usability.to_numpy()*10).astype(int),9)
    strata=eligible.family.astype(str)+'|'+pd.Series(bins,index=eligible.index).astype(str)
    matrix=pd.crosstab(eligible.page_id,strata).reindex(page_family.index,fill_value=0)
    full=matrix.sum().to_numpy(float);full/=full.sum()
    rng=np.random.default_rng(42)
    best=None
    for attempt in range(2000):
        chosen=np.concatenate([rng.choice(pages,len(pages)//2,replace=False) for pages in family_pages.values()])
        counts=matrix.loc[chosen].sum().to_numpy(float);n=counts.sum();distribution=counts/n
        objective=float(np.sum((distribution-full)**2/(full+.01))+(n/len(eligible)-.5)**2)
        key=(objective,tuple(sorted(int(i) for i in chosen)))
        if best is None or key<best[0]:best=(key,chosen)
    pages=np.sort(best[1])
    half=eligible[eligible.page_id.isin(pages)].copy();n=len(half)
    # Exact per-family usability-bin counts, while retaining every available page.
    for bin_count in [10,5]:
        whole=eligible.reset_index(drop=True).copy();half_copy=half.copy()
        whole['stratum']=whole.family+'|'+np.minimum((whole.usability*bin_count).astype(int),bin_count-1).astype(str)
        half_copy['stratum']=half_copy.family+'|'+np.minimum((half_copy.usability*bin_count).astype(int),bin_count-1).astype(str)
        levels=sorted(whole.stratum.unique());page_levels=sorted(whole.page_id.unique())
        strata_counts=half_copy.stratum.value_counts().reindex(levels,fill_value=0).to_numpy(float)
        rows=[(whole.page_id.to_numpy()==p).astype(float) for p in page_levels]
        rows.extend((whole.stratum.to_numpy()==s).astype(float) for s in levels)
        constraints=LinearConstraint(csr_matrix(np.vstack(rows)),np.r_[np.ones(50),strata_counts],np.r_[np.full(50,np.inf),strata_counts])
        cost=np.random.default_rng(43).uniform(-1,1,len(whole))
        solution=milp(cost,integrality=np.ones(len(whole)),bounds=Bounds(0,1),constraints=constraints,options={'time_limit':30})
        if solution.success:
            selected=whole.loc[solution.x>.5,'image_id']
            all_pages=eligible[eligible.image_id.isin(selected)].copy()
            break
    else:raise RuntimeError('No feasible page-covering stratified photograph sample')
    assert len(half)==len(all_pages) and half.image_id.is_unique and all_pages.image_id.is_unique
    assert half.page_id.nunique()==25 and all_pages.page_id.nunique()==50
    assert set(half.image_id)<=set(eligible.image_id) and set(all_pages.image_id)<=set(eligible.image_id)
    assert not set(validation.image_id)&set(half.image_id)
    assert not set(validation.image_id)&set(all_pages.image_id)
    for name,rows in [('half_pages',half),('all_pages_matched_images',all_pages)]:
        rows[['image_id']].to_csv(ROOT/name/'selected_ids.csv',index=False)
        rows.to_csv(ROOT/name/'selected_metadata.csv',index=False)
        rows[['page_id','family']].drop_duplicates().sort_values('page_id').to_csv(ROOT/name/'selected_pages.csv',index=False)
        cfg_path=ROOT/name/'config.yaml';cfg=yaml.safe_load(cfg_path.read_text())
        cfg['diversity'].update(selected_images=len(rows),selected_pages=rows.page_id.nunique(),
            photo_selection_seed=43,selection_usability_bins=bin_count)
        cfg_path.write_text(yaml.safe_dump(cfg))
    eligible.to_csv(ROOT/'inputs/full_training_metadata.csv',index=False)
    validation.to_csv(ROOT/'inputs/official_validation_metadata.csv',index=False)
    coverage=[];histograms=[];distributions=[]
    for name,rows in [('half_pages',half),('all_pages_matched_images',all_pages),('full_baseline',eligible)]:
        for family,part in rows.groupby('family'):
            coverage.append(dict(arm=name,family=family,images=len(part),pages=part.page_id.nunique(),image_fraction=len(part)/len(rows)))
        counts=np.histogram(rows.usability,bins=np.linspace(0,1,bin_count+1))[0]
        for i,count in enumerate(counts):histograms.append(dict(arm=name,lower=i/bin_count,upper=(i+1)/bin_count,images=int(count),fraction=count/len(rows)))
        distributions.append(dict(arm=name,images=len(rows),pages=rows.page_id.nunique(),target_mean=rows.usability.mean(),
            target_std=rows.usability.std(),target_ks_vs_full=ks_2samp(rows.usability,eligible.usability).statistic,
            target_wasserstein_vs_full=wasserstein_distance(rows.usability,eligible.usability)))
    pd.DataFrame(coverage).to_csv(ROOT/'inputs/family_balance.csv',index=False)
    pd.DataFrame(histograms).to_csv(ROOT/'inputs/usability_balance.csv',index=False)
    pd.DataFrame(distributions).to_csv(ROOT/'inputs/selection_summary.csv',index=False)
    audit=next(ROOT.parent.glob('*coverage_audit_584'))
    unfamiliarity=pd.read_csv(audit/'tables/unfamiliarity_per_validation_photo.csv')
    unfamiliarity=unfamiliarity[unfamiliarity.fold==0]
    assert set(unfamiliarity.image_id)==set(validation.image_id)
    unfamiliarity.to_csv(ROOT/'inputs/fixed_validation_unfamiliarity_quartiles.csv',index=False)
    validation_hash=hashlib.sha256('\n'.join(validation.image_id).encode()).hexdigest()
    result=dict(fold=0,selection_seed_pages=42,selection_seed_photos=43,
        page_selection_candidates=2000,page_selection_criterion='training-only family x usability-decile distribution balance, with image-count proportion near0.5',
        selected_pages=pages.tolist(),half_page_images=n,all_page_images=len(all_pages),
        usability_strata_bins=bin_count,photo_sampler='binary minimum-cost stratified selection; each training page represented; exact family x target-bin totals matched to half-pages arm',
        reduced_steps_per_epoch=n//32,reduced_total_steps=12*(n//32),baseline_steps_per_epoch=1461//32,
        official_validation_ids_sha256=validation_hash,validation_images=380,
        unfamiliarity_quartiles='frozen from full fold0 training-portion coverage audit for common comparison across arms',
        initialization='fresh ImageNet V1 in both runs; no successful fold checkpoint reused for initialization')
    (ROOT/'selection.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
