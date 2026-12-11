"""Final model construction and self-contained checkpoint loading."""
from __future__ import annotations
from pathlib import Path
import torch
import torch.nn as nn


def build_model(cfg: dict, prior: float = 0.5, pretrained: bool = True) -> nn.Module:
    m = cfg["model"]
    if m.get("type") != 'mobilenet_v3_large':
        raise ValueError("This adapter supports only its selected final configuration")
    from src.mobile import MobileNetRegressor
    return MobileNetRegressor(prior, m["encoder_micro_batch"], pretrained, m["encoder_lr_scale"], m["train_from"])


def load_checkpoint(path: str | Path) -> tuple[nn.Module, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_model(cfg, pretrained=False)  # checkpoints are self-contained: never download at inference
    model.load_state_dict(ck["state_dict"])
    return model, cfg
