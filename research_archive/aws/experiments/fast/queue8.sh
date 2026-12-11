#!/bin/sh
PY=/home/ec2-user/anaconda3/envs/pytorch/bin/python
cd /home/ec2-user/SageMaker/snap-or-retake/experiments/fast
while pgrep -f queue7.sh >/dev/null; do sleep 20; done
$PY -u fast.py --name lr3_s42 --lr 3e-4 --seed 42 --base lr2_s42 --note "LR 3e-4 (LR trend check after lr2 pass)"
$PY -u fast.py --name lr3_s43 --lr 3e-4 --seed 43 --base lr2_s43 --note "LR 3e-4 seed 43"
