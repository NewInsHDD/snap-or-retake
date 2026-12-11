#!/bin/sh
set -e
PY=/home/ec2-user/anaconda3/envs/pytorch/bin/python
cd /home/ec2-user/SageMaker/snap-or-retake/experiments/fast
$PY -u fast.py --name c5_s42 --note "control: parent ConvNeXt1024 LR1e-4, 5 epochs" 
$PY -u fast.py --name readpool5_s42 --head readpool --base c5_s42 --note "readability-weighted spatial pooling head (softmax text-mass x local readability)"
$PY -u fast.py --name c5_s43 --seed 43 --base c5_s42 --note "control seed 43 (noise floor)"
