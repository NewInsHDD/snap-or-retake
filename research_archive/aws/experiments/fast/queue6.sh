#!/bin/sh
PY=/home/ec2-user/anaconda3/envs/pytorch/bin/python
cd /home/ec2-user/SageMaker/snap-or-retake/experiments/fast
$PY -u fast.py --name c5_s44 --seed 44 --base c5_s42 --note "control seed 44 (noise floor, ensemble check)"
$PY -u fast.py --name lr2_s42 --lr 2e-4 --base c5_s42 --note "LR 2e-4 instead of 1e-4 (slower fitting hurt in dp1/llrd/r1536)"
