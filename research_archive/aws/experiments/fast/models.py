"""ConvNeXt-Tiny variants for fast fold-0/2 experiments.

head='meanmax'  : parent model (global mean + max pooling of the final map, linear head).
head='readpool' : readability-weighted pooling. CER is an average over characters, so the
                  prediction is a learned text-mass-weighted average of local readability:
                      u = sum_i softmax(a_i) * sigmoid(r_i)
                  a_i (where the text is) and r_i (how readable it is) come from each final
                  feature cell concatenated with the page-level mean descriptor (global context).
                  Initialised to uniform weights and the training prior, so it starts like the parent.
"""
import math
from pathlib import Path
import torch
from torch import nn
from torchvision.ops import StochasticDepth
from src.convnext import ConvNeXtTinyRegressor


class Net(ConvNeXtTinyRegressor):
    def __init__(self, head='meanmax', prior=.5, micro_batch=2, channels_last=False, drop_path=0.):
        super().__init__(prior, micro_batch, pretrained=False, encoder_lr_scale=1.0, train_from=0)
        self.head_type = head
        self.channels_last = channels_last
        # stochastic depth: torchvision's linear per-block schedule, max `drop_path` (0 = parent, disabled)
        self.drop_path = float(drop_path)
        sd = [m for m in self.encoder.modules() if isinstance(m, StochasticDepth)]
        for i, m in enumerate(sd):
            m.p = self.drop_path * i / (len(sd) - 1)
        width = self.head.in_features // 2
        if head == 'readpool':
            del self.head
            self.where = nn.Linear(2 * width, 1)
            self.read = nn.Linear(2 * width, 1)
            nn.init.zeros_(self.where.weight); nn.init.zeros_(self.where.bias)
            nn.init.normal_(self.read.weight, std=1e-3)
            p = min(max(float(prior), 1e-3), 1 - 1e-3)
            nn.init.constant_(self.read.bias, math.log(p / (1 - p)))
        elif head != 'meanmax':
            raise ValueError(head)

    def train(self, mode=True):
        super().train(mode)          # parent keeps the encoder in eval (stochastic depth off)
        if mode and self.drop_path > 0:
            for m in self.encoder.modules():
                if isinstance(m, StochasticDepth):
                    m.train()
        return self

    def feature_map(self, part):
        f = (part.expand(-1, 3, -1, -1) - self.imagenet_mean) / self.imagenet_std
        if self.channels_last:
            f = f.contiguous(memory_format=torch.channels_last)
        for stage in self.encoder['features'].children():
            f = stage(f)
        return f

    def forward(self, x, return_maps=False):
        outs, maps = [], []
        norm = self.encoder['norm']
        for part in x.split(self.micro_batch):
            f = self.feature_map(part)
            if self.head_type == 'meanmax':
                d = torch.cat([norm(f.mean((2, 3), keepdim=True)).flatten(1),
                               norm(f.amax((2, 3), keepdim=True)).flatten(1)], 1)
                outs.append(self.head(d).squeeze(1))
                continue
            local = norm(f).float().flatten(2).transpose(1, 2)              # B, HW, C (pretrained LayerNorm per cell)
            glob = norm(f.mean((2, 3), keepdim=True)).float().flatten(1)    # B, C
            z = torch.cat([local, glob[:, None].expand_as(local)], 2)
            a = self.where(z).squeeze(2)
            r = self.read(z).squeeze(2)
            w = a.softmax(1)
            p = (w * r.sigmoid()).sum(1).clamp(1e-5, 1 - 1e-5)
            outs.append(torch.logit(p))                                      # caller applies sigmoid
            if return_maps:
                maps.append((w.detach(), r.sigmoid().detach(), f.shape[2:]))
        out = torch.cat(outs)
        return (out, maps) if return_maps else out


class TVNet(nn.Module):
    """Other torchvision ImageNet backbones with the parent's recipe: encoder kept in eval mode
    (no stochastic depth / dropout, frozen BatchNorm statistics), mean+max pooling, linear head."""
    def __init__(self, arch, prior=.5, micro_batch=2, channels_last=False):
        super().__init__()
        import torchvision.models as tvm
        net = tvm.get_model(arch, weights='DEFAULT')
        if arch.startswith('convnext'):
            norm, width = net.classifier[0], net.classifier[-1].in_features
        else:   # efficientnet / regnet etc.: pooled vector gets a fresh LayerNorm
            width = net.classifier[-1].in_features if hasattr(net, 'classifier') else net.fc.in_features
            norm = nn.Sequential(nn.Flatten(1), nn.LayerNorm(width), nn.Unflatten(1, (width, 1, 1)))
        feats = net.features if hasattr(net, 'features') else nn.Sequential(net.stem, net.trunk_output)
        self.encoder = nn.ModuleDict({'features': feats, 'norm': norm})
        self.encoder_lr_scale, self.train_last_block = 1.0, True
        self.micro_batch, self.channels_last, self.head_type = micro_batch, channels_last, 'meanmax'
        self.register_buffer('imagenet_mean', torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer('imagenet_std', torch.tensor([.229, .224, .225])[None, :, None, None])
        self.head = nn.Linear(2 * width, 1)
        nn.init.normal_(self.head.weight, std=1e-3)
        p = min(max(float(prior), 1e-3), 1 - 1e-3)
        nn.init.constant_(self.head.bias, math.log(p / (1 - p)))

    def train(self, mode=True):
        super().train(mode); self.encoder.eval(); return self

    def forward(self, x):
        outs, norm = [], self.encoder['norm']
        for part in x.split(self.micro_batch):
            f = (part.expand(-1, 3, -1, -1) - self.imagenet_mean) / self.imagenet_std
            if self.channels_last: f = f.contiguous(memory_format=torch.channels_last)
            f = self.encoder['features'](f)
            d = torch.cat([norm(f.mean((2, 3), keepdim=True)).flatten(1),
                           norm(f.amax((2, 3), keepdim=True)).flatten(1)], 1)
            outs.append(self.head(d).squeeze(1))
        return torch.cat(outs)


class DinoNet(nn.Module):
    """DINOv2 ViT (public Meta checkpoint, Apache-2.0; loaded from the local torch.hub cache, no network) for the
    rectified page. Grey page -> 3 channels, ImageNet normalisation, resized on the GPU (area) to `size` (W x H,
    multiples of 14). Patch tokens back to the grid, LayerNorm'd mean + max pooling, linear head with zero weights and
    the training prior as bias (starts as the constant prior). Stochastic depth `drop_path` (linear schedule) in train().
    """
    def __init__(self, arch, prior=.5, micro_batch=4, size=(742, 1050), drop_path=.1):
        super().__init__()
        hub = str(Path(torch.hub.get_dir()) / 'facebookresearch_dinov2_main')
        self.encoder = torch.hub.load(hub, arch, source='local', pretrained=True, drop_path_rate=drop_path)
        width = self.encoder.embed_dim
        self.micro_batch, self.size, self.head_type, self.channels_last = micro_batch, tuple(size), 'meanmax', False
        self.register_buffer('imagenet_mean', torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer('imagenet_std', torch.tensor([.229, .224, .225])[None, :, None, None])
        self.head = nn.Linear(2 * width, 1)
        nn.init.zeros_(self.head.weight)
        p = min(max(float(prior), 1e-3), 1 - 1e-3)
        nn.init.constant_(self.head.bias, math.log(p / (1 - p)))

    def forward(self, x):
        outs = []
        w, h = self.size
        for part in x.split(self.micro_batch):
            if part.shape[-2:] != (h, w):
                part = torch.nn.functional.interpolate(part, size=(h, w), mode='area')
            f = (part.expand(-1, 3, -1, -1) - self.imagenet_mean) / self.imagenet_std
            t = self.encoder.forward_features(f)['x_norm_patchtokens']          # B, N, C (final LayerNorm applied)
            outs.append(self.head(torch.cat([t.mean(1), t.amax(1)], 1)).squeeze(1))
        return torch.cat(outs)


def dino_groups(model, wd, head_lr, top_lr, decay):
    """Layer-wise LR: head head_lr; last block top_lr; block i top_lr * decay^(n-1-i); patch/pos/tokens lowest.
    Weight decay on >1-dim weights only."""
    n = len(model.encoder.blocks); groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad: continue
        if name.startswith('head.'): lr = head_lr
        elif name.startswith('encoder.blocks.'): lr = top_lr * decay ** (n - 1 - int(name.split('.')[2]))
        elif name.startswith('encoder.norm.'): lr = top_lr
        else: lr = top_lr * decay ** n                                          # patch_embed, pos_embed, cls/register tokens
        key = (lr, p.ndim > 1 and not name.endswith(('pos_embed', 'cls_token', 'register_tokens', 'mask_token')))
        groups.setdefault(key, {'params': [], 'weight_decay': wd if key[1] else 0., 'lr': lr})['params'].append(p)
    return list(groups.values())
