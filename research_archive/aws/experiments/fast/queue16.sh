#!/bin/sh
PY=/home/ec2-user/anaconda3/envs/pytorch/bin/python
cd /home/ec2-user/SageMaker/snap-or-retake/experiments/fast
export TORCHINDUCTOR_COMPILE_THREADS=2 OMP_NUM_THREADS=2
exec 9>/home/ec2-user/SageMaker/snap-or-retake/experiments/fast/gpu.lock
flock 9
nice -n 10 $PY -u fast2.py --name cnxs12_s42 --channels-last --arch convnext_small --micro-batch 4 --seed 42 --lr 1e-4 --epochs 12 --base cnxs_s42 --note "ConvNeXt-Small with the long recipe (LR 1e-4, 12 ep)"
nice -n 10 $PY -u fast2.py --name cnxspl_s47 --channels-last --arch convnext_small --micro-batch 4 --seed 47 --base cnxs_s42 --pseudo c2_s42+c2_s43+e8_s42+pl3t_s44+cnxs_s42 --pseudo-weight .5 --note "ConvNeXt-Small + fold-safe pseudo-labels (5-model teacher incl. cnxs_s42), weight .5"
