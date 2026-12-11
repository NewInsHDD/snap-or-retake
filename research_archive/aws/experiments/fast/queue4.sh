#!/bin/sh
PY=/home/ec2-user/anaconda3/envs/pytorch/bin/python
cd /home/ec2-user/SageMaker/snap-or-retake/experiments/fast
while kill -0 95906 2>/dev/null; do sleep 30; done
$PY -u fast.py --name dp1_s42 --drop-path 0.1 --base c5_s42 --note "stochastic depth 0.1 (linear per block) during training"
$PY -u fast.py --name llrd75_s42 --llrd 0.75 --base c5_s42 --note "layer-wise LR decay 0.75 per ConvNeXt stage"
