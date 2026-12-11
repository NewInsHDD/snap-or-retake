#!/bin/sh
PY=/home/ec2-user/anaconda3/envs/pytorch/bin/python
cd /home/ec2-user/SageMaker/snap-or-retake/experiments/fast
export TORCHINDUCTOR_COMPILE_THREADS=2 OMP_NUM_THREADS=2
exec 9>/home/ec2-user/SageMaker/snap-or-retake/experiments/fast/gpu.lock
flock 9
nice -n 10 $PY -u fast2.py --name h12_s42 --channels-last --seed 42 --lr 1e-4 --epochs 12 --base c2_s42 --note "matched-machine handoff recipe: LR 1e-4, 12 ep (fast2 pipeline)"
nice -n 10 $PY -u fast2.py --name pl4t_s45 --channels-last --seed 45 --base pl3t_s44 --pseudo c2_s42+c2_s43+e8_s42+pl3t_s44 --pseudo-weight .5 --note "pseudo-label round 2: 4-model teacher incl. pl3t_s44, weight .5"
