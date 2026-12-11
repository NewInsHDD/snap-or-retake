#!/bin/sh
PY=/home/ec2-user/anaconda3/envs/pytorch/bin/python
cd /home/ec2-user/SageMaker/snap-or-retake/experiments/fast
export TORCHINDUCTOR_COMPILE_THREADS=2 OMP_NUM_THREADS=2
exec 9>/home/ec2-user/SageMaker/snap-or-retake/experiments/fast/gpu.lock
flock 9
nice -n 10 $PY -u fast2.py --name pl7t_s48 --channels-last --seed 48 --base pl4t_s45 --pseudo c2_s42+c2_s43+e8_s42+pl3t_s44+cnxs_s42+h12_s42+pl4t_s45 --pseudo-weight .5 --note "pseudo-label round 3: teacher = all 7 completed members, weight .5"
nice -n 10 $PY -u fast2.py --name cnxspl7_s47 --channels-last --arch convnext_small --micro-batch 4 --seed 47 --base cnxs_s42 --pseudo c2_s42+c2_s43+e8_s42+pl3t_s44+cnxs_s42+h12_s42+pl4t_s45 --pseudo-weight .5 --note "ConvNeXt-Small + fold-safe pseudo-labels (7-member teacher), weight .5"
