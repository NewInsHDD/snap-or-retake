#!/bin/sh
PY=/home/ec2-user/anaconda3/envs/pytorch/bin/python
cd /home/ec2-user/SageMaker/snap-or-retake/experiments/fast
export TORCHINDUCTOR_COMPILE_THREADS=2 OMP_NUM_THREADS=2
exec 9>/home/ec2-user/SageMaker/snap-or-retake/experiments/fast/gpu.lock
flock -n 9 || { echo "another queue holds the GPU lock"; exit 1; }
nice -n 10 $PY -u fast2.py --name c2_s42 --channels-last --seed 42 --note "fast2 control: LR 2e-4, 5 ep, 4 folds"
nice -n 10 $PY -u fast2.py --name e8_s42 --channels-last --seed 42 --epochs 8 --base c2_s42 --note "8 epochs instead of 5 (LR 2e-4)"
