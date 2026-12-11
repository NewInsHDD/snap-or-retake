"""Independent document regression adapter around official DINOv2 ViT-B/14."""
import os,json,math,random
from pathlib import Path
import cv2,numpy as np,torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch.utils.data import Dataset,DataLoader
from dinov2.hub.backbones import dinov2_vitb14
from src.data import assign_folds,worker_init
R=Path(os.environ['EXPERIMENT_DIR'])
def cfg():return json.loads((R/'config.json').read_text())
def seed(value=42):
 random.seed(value);np.random.seed(value);torch.manual_seed(value);torch.cuda.manual_seed_all(value)
def atomic(path,data):
 temp=path.with_name(path.name+'.tmp');temp.write_text(json.dumps(data,indent=2,allow_nan=False));temp.replace(path)
class Photos99(Dataset):
 def __init__(self,table,split='train',augment=False):self.table=table.reset_index(drop=True);self.split=split;self.augment=augment;self.c=cfg()
 def __len__(self):return len(self.table)
 def __getitem__(self,i):
  row=self.table.iloc[i];path=Path(self.c['data']['cache'])/self.split/f'{row.image_id}.png';x=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
  if x is None or list(x.shape)!=self.c['data']['shape']:raise ValueError(f'Bad cache tensor {path}')
  h,w=x.shape
  if self.augment:
   if np.random.rand()<.5:x=x[:,::-1]
   s=self.c['train']['max_shift'];pad=np.pad(x,s,constant_values=128);dy,dx=np.random.randint(0,2*s+1,size=2);x=pad[dy:dy+h,dx:dx+w]
  return torch.from_numpy(np.ascontiguousarray(x)[None]).float()/255,torch.tensor(float(row.usability) if 'usability' in self.table else float('nan'),dtype=torch.float32)
def loader(table,split='train',augment=False,batch=None):
 c=cfg();g=torch.Generator().manual_seed(c['seed']);batch=batch or c['train']['effective_batch']
 return DataLoader(Photos99(table,split,augment),batch_size=batch,shuffle=augment,drop_last=augment,num_workers=c['train']['num_workers'],pin_memory=True,generator=g,worker_init_fn=worker_init,persistent_workers=c['train']['num_workers']>0)
class Model99(nn.Module):
 def __init__(self,prior=.5,pretrained=True):
  super().__init__();c=cfg();self.backbone=dinov2_vitb14(pretrained=False,drop_path_rate=c['model']['drop_path_rate']);self.checkpointing=c['model']['gradient_checkpointing']
  if pretrained:self.backbone.load_state_dict(torch.load(c['model']['weights'],map_location='cpu',weights_only=True),strict=True)
  assert self.backbone.num_register_tokens==0 and len(self.backbone.blocks)==12
  self.backbone.requires_grad_(True);self.head=nn.Linear(1536,1);nn.init.normal_(self.head.weight,std=.001);prior=np.clip(prior,.001,.999);nn.init.constant_(self.head.bias,math.log(prior/(1-prior)))
  self.register_buffer('mean',torch.tensor(c['data']['mean'])[None,:,None,None]);self.register_buffer('std',torch.tensor(c['data']['std'])[None,:,None,None])
 def rgb(self,x):return (x.expand(-1,3,-1,-1)-self.mean)/self.std
 def spatial(self,x):
  rgb=self.rgb(x);tokens=self.backbone.prepare_tokens_with_masks(rgb)
  for block in self.backbone.blocks:
   tokens=checkpoint(block,tokens,use_reentrant=False,preserve_rng_state=True) if self.training and self.checkpointing else block(tokens)
  norm=self.backbone.norm(tokens);spatial=norm[:,1+self.backbone.num_register_tokens:];assert spatial.shape[1]==(x.shape[-2]//14)*(x.shape[-1]//14)
  return spatial
 def forward(self,x):
  p=self.spatial(x);return self.head(torch.cat([p.mean(1),p.amax(1)],dim=1)).squeeze(1)
def optimizer_for(model):
 c=cfg()['train'];modules=dict(model.named_modules());groups={};rows=[]
 for name,p in model.named_parameters():
  if name.startswith('head.'):layer='head';lr=c['head_lr']
  elif name.startswith('backbone.blocks.'):
   i=int(name.split('.')[2]);layer=f'block{i}';lr=c['last_block_lr']*c['llrd']**(11-i)
  elif name.startswith('backbone.norm.'):layer='final_norm';lr=c['last_block_lr']
  else:layer='embedding';lr=c['last_block_lr']*c['llrd']**12
  owner=modules[name.rsplit('.',1)[0]] if '.' in name else model
  decay=0. if name.endswith('.bias') or isinstance(owner,nn.LayerNorm) else c['weight_decay'];key=(layer,lr,decay);groups.setdefault(key,[]).append(p);rows.append(dict(parameter=name,layer=layer,base_lr=lr,weight_decay=decay,numel=p.numel()))
 param_groups=[dict(params=params,lr=lr,weight_decay=wd,layer=layer) for (layer,lr,wd),params in groups.items()]
 return torch.optim.AdamW(param_groups),rows
def accumulated_backward(model,x,y,micro):
 # BF16: float32 mean BCE, no GradScaler. Sum each microbatch / full batch N.
 total=0.;n=len(y)
 for start in range(0,n,micro):
  a=x[start:start+micro].cuda(non_blocking=True);b=y[start:start+micro].cuda(non_blocking=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(a);loss=torch.nn.functional.binary_cross_entropy_with_logits(logits.float(),b,reduction='sum')/n
  loss.backward();total+=float(loss.detach())
 return total
@torch.inference_mode()
def predict(model,table,micro,split='train'):
 model.eval();out=[]
 for x,_ in loader(table,split,False,micro):
  with torch.autocast('cuda',dtype=torch.bfloat16):logits=model(x.cuda(non_blocking=True))
  out.append(logits.float().sigmoid().cpu().numpy())
 return np.concatenate(out)
def rmse(table,p,scored=False):
 mask=table.eval_ok.to_numpy()==1 if scored else np.ones(len(table),bool);return float(np.sqrt(np.mean((np.asarray(p)[mask]-table.usability.to_numpy(np.float64)[mask])**2)))
