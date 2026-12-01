"""Pretrained ConvNeXt-Tiny regression with fixed early stages and mean/max pooling."""
from __future__ import annotations

import math
import torch
from torch import nn
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny


class ConvNeXtTinyRegressor(nn.Module):
    def __init__(self, prior=.5, micro_batch=2, pretrained=True,
                 encoder_lr_scale=.01, train_from=2):
        super().__init__()
        if micro_batch < 1 or not 0 < encoder_lr_scale <= 1:
            raise ValueError("Invalid microbatch or encoder LR scale")
        net = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None)
        width = net.classifier[-1].in_features
        self.encoder = nn.ModuleDict({'features': net.features, 'norm': net.classifier[0]})
        features = self.encoder['features']
        if not 0 <= train_from < len(features):
            raise ValueError("train_from must select an encoder stage")
        self.train_from = train_from
        features.requires_grad_(False)
        for stage in list(features.children())[train_from:]:
            stage.requires_grad_(True)
        self.encoder_lr_scale = encoder_lr_scale
        self.train_last_block = True  # optimizer's existing encoder/head LR convention
        self.micro_batch = micro_batch
        self.encoder.eval()  # disable stochastic depth; LayerNorm has no running statistics
        self.register_buffer('imagenet_mean', torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer('imagenet_std', torch.tensor([.229, .224, .225])[None, :, None, None])
        self.head = nn.Linear(2 * width, 1)
        nn.init.normal_(self.head.weight, std=1e-3)
        p = min(max(float(prior), 1e-3), 1 - 1e-3)
        nn.init.constant_(self.head.bias, math.log(p / (1-p)))

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, x):
        outputs = []
        stages = list(self.encoder['features'].children())
        norm = self.encoder['norm']
        for part in x.split(self.micro_batch):
            with torch.no_grad():
                features = (part.expand(-1, 3, -1, -1)-self.imagenet_mean)/self.imagenet_std
                for stage in stages[:self.train_from]:
                    features = stage(features)
            for stage in stages[self.train_from:]:
                features = stage(features)
            # Keep the pretrained classifier's final LayerNorm; normalize each
            # pooled C-vector before concatenation, with shared pretrained weights.
            average = norm(features.mean((2, 3), keepdim=True)).flatten(1)
            maximum = norm(features.amax((2, 3), keepdim=True)).flatten(1)
            outputs.append(torch.cat([average, maximum], dim=1))
        return self.head(torch.cat(outputs)).squeeze(1)
