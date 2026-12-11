#!/bin/sh
# Declared 2026-12-09 10:40 (after public 0.12380 for x2h12+xcnxs12+xk12). 22k pretraining helped Tiny (xk12 .111458 vs
# xh12 .111850 plain mean of halves). Same single change for the other members' architectures:
#  1) xks12 = xcnxs12 (Small, cross-half pseudo, teacher h12_s42+cnxs12_s42, w .5, LR 1e-4, 12 ep, seed 42, mb 4) with the
#     official ImageNet-22k->1k ConvNeXt-S init (sha256 059405f8..., converted by convert_convnext22k.py, strict load).
#     Accept as replacement of xcnxs12 if plain-mean OOF <= xcnxs12 .111593.
#  2) xk384 = xk12 with the 22k->1k checkpoint fine-tuned at 384 px (sha256 f22f8850...). Hypothesis: higher-res
#     fine-tuned filters suit 1024 input. Accept as replacement of xk12 if plain-mean OOF <= xk12 .111458.
PY=/home/ec2-user/anaconda3/envs/pytorch/bin/python
cd /home/ec2-user/SageMaker/snap-or-retake/experiments/fast
export TORCHINDUCTOR_COMPILE_THREADS=2 OMP_NUM_THREADS=2
exec 9>/home/ec2-user/SageMaker/snap-or-retake/experiments/fast/gpu.lock
flock 9
T=h12_s42+cnxs12_s42; C=cache/torch/hub/checkpoints
WS=$C/convnext_small_22k_1k_224_tv.pth
nice -n 10 $PY -u fast2.py --name xks12a_s42 --channels-last --arch convnext_small --micro-batch 4 --seed 42 --lr 1e-4 --epochs 12 --weights $WS --pseudo $T --pseudo-weight .5 --pseudo-half 0 --note "ImageNet-22k init Small; cross-half pseudo half 0; val contaminated, use xps_combine"
nice -n 10 $PY -u fast2.py --name xks12b_s42 --channels-last --arch convnext_small --micro-batch 4 --seed 42 --lr 1e-4 --epochs 12 --weights $WS --pseudo $T --pseudo-weight .5 --pseudo-half 1 --note "ImageNet-22k init Small; cross-half pseudo half 1; val contaminated, use xps_combine"
$PY xps_combine.py xks12_s42 xks12a_s42 xks12b_s42 xcnxs12_s42
OMP_NUM_THREADS=1 $PY -u tta_eval.py xks12a_s42 xks12b_s42
W3=$C/convnext_tiny_22k_1k_384_tv.pth
nice -n 10 $PY -u fast2.py --name xk384a_s42 --channels-last --seed 42 --lr 1e-4 --epochs 12 --weights $W3 --pseudo $T --pseudo-weight .5 --pseudo-half 0 --note "ImageNet-22k->1k@384 init Tiny; cross-half pseudo half 0; val contaminated, use xps_combine"
nice -n 10 $PY -u fast2.py --name xk384b_s42 --channels-last --seed 42 --lr 1e-4 --epochs 12 --weights $W3 --pseudo $T --pseudo-weight .5 --pseudo-half 1 --note "ImageNet-22k->1k@384 init Tiny; cross-half pseudo half 1; val contaminated, use xps_combine"
$PY xps_combine.py xk384_s42 xk384a_s42 xk384b_s42 xk12_s42
OMP_NUM_THREADS=1 $PY -u tta_eval.py xk384a_s42 xk384b_s42
