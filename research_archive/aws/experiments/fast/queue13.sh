#!/bin/sh
PY=/home/ec2-user/anaconda3/envs/pytorch/bin/python
cd /home/ec2-user/SageMaker/snap-or-retake/experiments/fast
export TORCHINDUCTOR_COMPILE_THREADS=2 OMP_NUM_THREADS=2
exec 9>/home/ec2-user/SageMaker/snap-or-retake/experiments/fast/gpu.lock
flock 9
nice -n 10 $PY -u fast2.py --name pl3t_s44 --channels-last --seed 44 --base c2_s42 --pseudo c2_s42+c2_s43+e8_s42 --pseudo-weight .5 --note "fold-safe pseudo-labels, 3-model teacher c2_s42+c2_s43+e8_s42, weight .5"
while [ ! -f /home/ec2-user/SageMaker/snap-or-retake/cache/letterbox_u8/test_1536_ids.json ]; do sleep 30; done
nice -n 10 $PY -u fast2.py --name r15_s42 --channels-last --size 1536 --micro-batch 4 --seed 42 --base c2_s42 --note "1536 input, LR 2e-4, mb 4, 5 ep"
