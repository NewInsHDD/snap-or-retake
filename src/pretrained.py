"""Frozen ImageNet ResNet-18 features with the reference's mean/max pooling head."""
from __future__ import annotations

import math

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class FrozenResNet18(nn.Module):
    def __init__(self, prior: float = 0.5, micro_batch: int = 2, pretrained: bool = True,
                 train_last_block: bool = False, encoder_lr_scale: float = 0.01,
                 train_stages: int = 1):
        super().__init__()
        if micro_batch < 1:
            raise ValueError("micro_batch must be positive")
        backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.encoder = nn.Sequential(*list(backbone.children())[:-2])
        self.encoder.requires_grad_(False)
        if train_stages not in (1, 2, 3, 8):
            raise ValueError("train_stages must be 1, 2, 3 or 8 (the entire encoder)")
        self.train_stages = train_stages
        self.train_last_block = train_last_block
        self.encoder_lr_scale = encoder_lr_scale
        if not 0 < encoder_lr_scale <= 1:
            raise ValueError("encoder_lr_scale must be in (0, 1]")
        if train_last_block:
            for stage in list(self.encoder.children())[-train_stages:]:
                stage.requires_grad_(True)
        self.encoder.eval()
        self.micro_batch = micro_batch
        self.register_buffer("imagenet_mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("imagenet_std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])
        self.head = nn.Linear(1024, 1)
        nn.init.normal_(self.head.weight, std=1e-3)
        p = min(max(float(prior), 1e-3), 1 - 1e-3)
        nn.init.constant_(self.head.bias, math.log(p / (1-p)))

    def train(self, mode: bool = True):
        super().train(mode)
        # Frozen BatchNorm must never learn from held-out/test images or drift in training.
        self.encoder.eval()
        return self

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        features = []
        for part in x.split(self.micro_batch):
            rgb = part.expand(-1, 3, -1, -1)
            if self.train_last_block:
                with torch.no_grad():
                    f = (rgb-self.imagenet_mean)/self.imagenet_std
                    for layer in list(self.encoder.children())[:-self.train_stages]:
                        f = layer(f)
                # Eval-mode BatchNorm keeps its statistics, but affine weights can learn.
                for stage in list(self.encoder.children())[-self.train_stages:]:
                    f = stage(f)
            else:
                with torch.no_grad():
                    f = self.encoder((rgb-self.imagenet_mean)/self.imagenet_std)
            features.append(torch.cat([f.mean((2, 3)), f.amax((2, 3))], dim=1))
        return torch.cat(features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(x)).squeeze(1)
