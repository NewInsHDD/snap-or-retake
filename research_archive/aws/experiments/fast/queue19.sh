#!/bin/sh
PY=/home/ec2-user/anaconda3/envs/pytorch/bin/python
cd /home/ec2-user/SageMaker/snap-or-retake/experiments/fast
export TORCHINDUCTOR_COMPILE_THREADS=2 OMP_NUM_THREADS=2
exec 9>/home/ec2-user/SageMaker/snap-or-retake/experiments/fast/gpu.lock
flock 9
nice -n 10 $PY -u fast2.py --name h12plTS_s42 --channels-last --seed 42 --lr 1e-4 --epochs 12 --base h12_s42 --pseudo h12_s42+cnxs12_s42 --pseudo-weight .5 --note "Tiny long recipe + fold-safe pseudo-labels; teacher = mean of labelled-only Tiny+Small (h12_s42, cnxs12_s42)"
nice -n 10 $PY -u fast2.py --name cnxs12plTS_s42 --channels-last --arch convnext_small --micro-batch 4 --seed 42 --lr 1e-4 --epochs 12 --base cnxs12_s42 --pseudo h12_s42+cnxs12_s42 --pseudo-weight .5 --note "Small long recipe + fold-safe pseudo-labels; teacher = mean of labelled-only Tiny+Small"
