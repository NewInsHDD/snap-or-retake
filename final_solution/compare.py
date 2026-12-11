"""ID-aligned verification only; never used to generate model predictions."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


def load(path,column):
    with path.open(newline='',encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    ids=[r['image_id'] for r in rows]
    if not ids or len(ids)!=len(set(ids)):raise ValueError(f'Empty/duplicate IDs: {path}')
    values={r['image_id']:float(r[column]) for r in rows}
    if not all(math.isfinite(v) for v in values.values()):raise ValueError(f'Nonfinite values: {path}')
    return ids,values


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('actual',type=Path);p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--column',default='usability');p.add_argument('--reference-column')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--allow-subset',action='store_true',help='Explicit diagnostic-subset comparison only')
    p.add_argument('--atol',type=float,default=0.0)
    a=p.parse_args();ids,x=load(a.actual,a.column);refs,y=load(a.reference,a.reference_column or a.column)
    if not set(ids)<=set(refs) or (not a.allow_subset and set(ids)!=set(refs)):raise ValueError('Image coverage differs')
    delta=[x[i]-y[i] for i in ids];v=sorted(abs(d) for d in delta)
    expected_order=[i for i in refs if i in x]
    result=dict(n=len(ids),reference_n=len(refs),same_order=ids==refs,
                actual_sha256=hashlib.sha256(a.actual.read_bytes()).hexdigest(),
                reference_sha256=hashlib.sha256(a.reference.read_bytes()).hexdigest(),
                max_abs=max(v),mean_abs=statistics.mean(v),rms=math.sqrt(statistics.mean(d*d for d in delta)),
                absolute_quantiles={str(q):v[round((len(v)-1)*q)] for q in [0,.5,.9,.95,.99,1]},
                declared_atol=a.atol,within_declared_atol=max(v)<=a.atol,diagnostic_subset=a.allow_subset,
                matched_reference_order=ids==expected_order,quantile_method='nearest')
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    if not result['within_declared_atol'] or not result['matched_reference_order']:raise SystemExit(1)


if __name__=='__main__':main()
