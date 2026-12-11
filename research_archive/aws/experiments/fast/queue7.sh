#!/bin/sh
PY=/home/ec2-user/anaconda3/envs/pytorch/bin/python
cd /home/ec2-user/SageMaker/snap-or-retake/experiments/fast
$PY -u fast.py --name lr2_s43 --lr 2e-4 --seed 43 --base c5_s43 --note "seed check: LR 2e-4, seed 43"
$PY -u fast.py --name lr2_s44 --lr 2e-4 --seed 44 --base c5_s44 --note "seed check: LR 2e-4, seed 44"
