#!/bin/sh
PY=/home/ec2-user/anaconda3/envs/pytorch/bin/python
cd /home/ec2-user/SageMaker/snap-or-retake/experiments/fast
export TORCHINDUCTOR_COMPILE_THREADS=2 OMP_NUM_THREADS=2
exec 9>/home/ec2-user/SageMaker/snap-or-retake/experiments/fast/gpu.lock
flock 9
nice -n 10 $PY -u fast2.py --name cnxs_s42 --channels-last --arch convnext_small --micro-batch 4 --seed 42 --base c2_s42 --note "ConvNeXt-Small backbone, LR 2e-4, mb 4, 5 ep (architecture-diverse member)"
