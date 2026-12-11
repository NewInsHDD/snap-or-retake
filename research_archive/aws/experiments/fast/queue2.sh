#!/bin/sh
PY=/home/ec2-user/anaconda3/envs/pytorch/bin/python
cd /home/ec2-user/SageMaker/snap-or-retake/experiments/fast
while kill -0 80802 2>/dev/null; do sleep 30; done
$PY -u fast.py --name r1536_s42 --size 1536 --base c5_s42 --note "input/cache 1536 instead of 1024"
