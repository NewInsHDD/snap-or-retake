#!/bin/sh
# Declared 2026-12-09 06:20. One change vs xh12_s42: ConvNeXt-T initialised from the official ImageNet-22k->1k
# checkpoint (facebookresearch/ConvNeXt, MIT) instead of torchvision IMAGENET1K_V1. Everything else identical to xh12
# (teacher h12_s42+cnxs12_s42, cross-half pool, weight .5, LR 1e-4, 12 ep, seed 42, micro-batch 8).
# Hypothesis: 22k pretraining (more classes incl. text/document-like) gives better and less correlated features ->
# better standalone and a less correlated ensemble member. Accept as member if plain-mean OOF <= xh12 (.111850).
PY=/home/ec2-user/anaconda3/envs/pytorch/bin/python
cd /home/ec2-user/SageMaker/snap-or-retake/experiments/fast
export TORCHINDUCTOR_COMPILE_THREADS=2 OMP_NUM_THREADS=2
exec 9>/home/ec2-user/SageMaker/snap-or-retake/experiments/fast/gpu.lock
flock 9
T=h12_s42+cnxs12_s42; W=cache/torch/hub/checkpoints/convnext_tiny_22k_1k_224_tv.pth
nice -n 10 $PY -u fast2.py --name xk12a_s42 --channels-last --seed 42 --lr 1e-4 --epochs 12 --weights $W --pseudo $T --pseudo-weight .5 --pseudo-half 0 --note "ImageNet-22k init; cross-half pseudo half 0, Tiny long recipe; val contaminated, use xps_combine"
nice -n 10 $PY -u fast2.py --name xk12b_s42 --channels-last --seed 42 --lr 1e-4 --epochs 12 --weights $W --pseudo $T --pseudo-weight .5 --pseudo-half 1 --note "ImageNet-22k init; cross-half pseudo half 1, Tiny long recipe; val contaminated, use xps_combine"
$PY xps_combine.py xk12_s42 xk12a_s42 xk12b_s42 xh12_s42
OMP_NUM_THREADS=1 $PY -u tta_eval.py xk12a_s42 xk12b_s42
