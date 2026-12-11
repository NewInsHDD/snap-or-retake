#!/bin/sh
PY=/home/ec2-user/anaconda3/envs/pytorch/bin/python
cd /home/ec2-user/SageMaker/snap-or-retake/experiments/fast
while kill -0 95210 2>/dev/null; do sleep 30; done
$PY -u fast.py --name pl5_s42 --pseudo c5_s42 --pseudo-weight 0.5 --base c5_s42 --note "fold-safe pseudo-labelled test photos (teacher c5_s42), weight .5"
