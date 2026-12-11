"""ImageNet MobileNetV3-Large with fixed early blocks and mean/max regression pooling."""
from __future__ import annotations

import math
import torch
from torch import nn
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large


class MobileNetRegressor(nn.Module):
    def __init__(self, prior=.5, micro_batch=2, pretrained=True,
                 encoder_lr_scale=.01, train_from=2):
        super().__init__()
        if micro_batch < 1 or not 0 < encoder_lr_scale <= 1:
            raise ValueError("Invalid microbatch or encoder LR scale")
        net = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None)
        width = net.features[-1].out_channels
        self.encoder = net.features
        if not 0 <= train_from < len(self.encoder):
            raise ValueError("train_from must select an encoder stage")
        self.train_from = train_from
        self.encoder.requires_grad_(False)
        for block in list(self.encoder.children())[train_from:]:
            block.requires_grad_(True)
        self.encoder_lr_scale = encoder_lr_scale
        # Existing optimizer distinguishes head/encoder rates with this flag.
        self.train_last_block = True
        self.micro_batch = micro_batch
        self.encoder.eval()
        self.register_buffer("imagenet_mean", torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer("imagenet_std", torch.tensor([.229, .224, .225])[None, :, None, None])
        self.head = nn.Linear(2 * width, 1)
        nn.init.normal_(self.head.weight, std=1e-3)
        p = min(max(float(prior), 1e-3), 1 - 1e-3)
        nn.init.constant_(self.head.bias, math.log(p / (1-p)))

    def train(self, mode=True):
        super().train(mode)
        # Fixed BN statistics and disabled stochastic depth, as a controlled
        # backbone comparison; trainable encoder parameters still get gradients.
        self.encoder.eval()
        return self

    def forward(self, x):
        pooled = []
        blocks = list(self.encoder.children())
        for part in x.split(self.micro_batch):
            with torch.no_grad():
                features = (part.expand(-1, 3, -1, -1)-self.imagenet_mean)/self.imagenet_std
                for block in blocks[:self.train_from]:
                    features = block(features)
            for block in blocks[self.train_from:]:
                features = block(features)
            pooled.append(torch.cat([features.mean((2, 3)), features.amax((2, 3))], dim=1))
        return self.head(torch.cat(pooled)).squeeze(1)
