#!/bin/sh
PY=/home/ec2-user/anaconda3/envs/pytorch/bin/python
cd /home/ec2-user/SageMaker/snap-or-retake/experiments/fast
while kill -0 165627 2>/dev/null; do sleep 30; done
$PY -u fast.py --name pl5_s43 --seed 43 --pseudo c5_s43 --pseudo-weight 0.5 --base c5_s43 --note "seed check: pseudo-labels, student seed 43, teacher c5_s43, weight .5"
$PY -u fast.py --name llrd75_s42 --llrd 0.75 --base c5_s42 --note "layer-wise LR decay 0.75 per ConvNeXt stage"
