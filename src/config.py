"""The config, and what every run sets up first: the seed, the device, the mixed precision."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path = ROOT / "configs" / "reference.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def autocast(dev: torch.device, enabled: bool = True, precision: str | None = None):
    """Explicit FP16/FP32, or native BF16 by default; never enable emulated BF16."""
    if precision not in (None, "fp16", "bf16", "fp32"):
        raise ValueError(f"unknown precision {precision!r}")
    native_bf16 = dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    if precision == "bf16" and enabled and dev.type == "cuda" and not native_bf16:
        raise ValueError("BF16 requires native GPU support; use FP16 on T4")
    on = enabled and dev.type == "cuda" and precision != "fp32" and (precision == "fp16" or native_bf16)
    return torch.autocast(dev.type, dtype=dtype, enabled=on)
