import sys, pandas as pd
from pathlib import Path
sys.path.insert(0,'.')
from src.data import resize_photo
size=int(sys.argv[1])
P=Path('/home/ec2-user/SageMaker/snap-or-retake'); raw=P/'cache/raw_links/9ce39b81ef0b1e47'
out=P/f'cache/resize{size}/9ce39b81ef0b1e47_samefn'
n=0
for split,csv in [('train','train.csv'),('test','sample_submission.csv')]:
    for i in pd.read_csv(raw/csv).image_id:
        src=raw/split/f'{i}.jpg'; dst=out/f'{split}_{size}'/f'{i}.jpg'
        if not dst.exists(): resize_photo(src,dst,size); n+=1
print('done',out,'created',n)
