#!/bin/sh
PY=/home/ec2-user/anaconda3/envs/pytorch/bin/python
cd /home/ec2-user/SageMaker/snap-or-retake/experiments/fast
export TORCHINDUCTOR_COMPILE_THREADS=2 OMP_NUM_THREADS=2
exec 9>/home/ec2-user/SageMaker/snap-or-retake/experiments/fast/gpu.lock
flock 9
T=h12_s42+cnxs12_s42
nice -n 10 $PY -u fast2.py --name xh12a_s42 --channels-last --seed 42 --lr 1e-4 --epochs 12 --pseudo $T --pseudo-weight .5 --pseudo-half 0 --note "cross-half pseudo, half 0 (pool = test + fold-k val), Tiny long recipe; val score here is contaminated, use xps_combine"
nice -n 10 $PY -u fast2.py --name xh12b_s42 --channels-last --seed 42 --lr 1e-4 --epochs 12 --pseudo $T --pseudo-weight .5 --pseudo-half 1 --note "cross-half pseudo, half 1 (pool = test + fold-k val), Tiny long recipe; val score here is contaminated, use xps_combine"
$PY xps_combine.py xh12_s42 xh12a_s42 xh12b_s42 h12_s42
