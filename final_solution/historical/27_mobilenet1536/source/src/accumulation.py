"""Bound activation memory while keeping the effective batch and update frequency."""
from src.config import autocast
from src.loss import loss_fn


def backward_batch(model, x, y, dev, amp, micro_batch_size, scaler=None, precision=None):
    if not isinstance(micro_batch_size, int) or micro_batch_size < 1:
        raise ValueError("micro_batch_size must be a positive integer")
    # Batch-dependent layers would change the experiment when splitting batches.
    import torch
    if any(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) and m.training
           for m in model.modules()):
        raise ValueError("gradient accumulation requires BatchNorm in eval mode")
    total = 0.0
    for part, targets in zip(x.split(micro_batch_size), y.split(micro_batch_size)):
        part, targets = part.to(dev, non_blocking=True), targets.to(dev, non_blocking=True)
        with autocast(dev, amp, precision):
            logits = model(part)
        loss = loss_fn(logits, targets) * (len(part) / len(x))
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        total += loss.detach().item()
    return total
