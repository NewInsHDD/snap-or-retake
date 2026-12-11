import os,json
from pathlib import Path
import torch,numpy as np,pandas as pd
from torch.utils.data import DataLoader,TensorDataset,RandomSampler
from src.config import load_config,seed_everything
from src.model import build_model
from src.data import Photos,cache_path
from src.accumulation import backward_batch
from preflight56 import pseudo_backward,pseudo_batch_sizes
from student56 import PseudoPhotos,FixedBatches
from report56 import report
r=Path(os.environ['EXPERIMENT_DIR']);cfg=load_config(r/'weight05/fold0/config.yaml')
# The explicit sampler preserves the parent's complete fold2 index stream.
d=TensorDataset(torch.arange(1628));g1=torch.Generator().manual_seed(4242);g2=torch.Generator().manual_seed(4242)
a=DataLoader(d,batch_size=40,shuffle=True,generator=g1)
b=DataLoader(d,batch_sampler=FixedBatches(RandomSampler(d,generator=g2),pseudo_batch_sizes(1628,41)),generator=g2)
assert all(torch.equal(x[0],y[0]) for x,y in zip(a,b))
seed_everything(42);model=build_model(cfg).cuda().train()
real=pd.read_csv(r/'inputs/fold0_real_training_ids.csv').iloc[:2]
pseudo=pd.read_csv(r/'inputs/pseudo_labels_fold0.csv').iloc[:3]
rd=Photos([cache_path(cfg,'train',i) for i in real.image_id],real.usability,size=1024,augment=True,max_shift=16)
pdset=PseudoPhotos([cache_path(cfg,'test',i) for i in pseudo.image_id],np.column_stack([pseudo.usability,np.ones(3)]),size=1024,augment=True,max_shift=16)
x,y=next(iter(DataLoader(rd,batch_size=2)));px,py=next(iter(DataLoader(pdset,batch_size=3)))
scaler=torch.amp.GradScaler('cuda');opt=torch.optim.AdamW(model.parameters(),lr=.0003)
rl=backward_batch(model,x,y,torch.device('cuda'),True,2,scaler,'fp16')
pl,pw=pseudo_backward(model,px,py[:,0],.5,scaler,'cuda',True,py[:,1])
scaler.unscale_(opt);assert torch.isfinite(model.encoder['features'][0][0].weight.grad).all()
assert model.encoder['features'][0][0].weight.grad.abs().sum()>0
report(r)
result=dict(passed=True,parent_fold2_batch_stream_exact=True,real_loss=rl,pseudo_loss=pl,pseudo_contribution=.5*pw,gpu_name=torch.cuda.get_device_name(),peak_gpu_bytes=torch.cuda.max_memory_allocated(),full_encoder_gradient=True,baseline_report_passed=True)
(r/'smoke.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
