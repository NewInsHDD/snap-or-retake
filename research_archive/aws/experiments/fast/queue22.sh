#!/bin/sh
# Round 2 cross-half pseudo-labels (declared 2026-12-08 22:10, before xcnxs12 finished).
# Teacher = equal mean of the honest (routed) cross-half round-1 runs xh12_s42 + xcnxs12_s42: for every pool photo the
# teacher label comes from round-1 models that never trained on that photo, and no fold-k label is used anywhere for fold k.
# Same pool / hash halves / long recipe / weight .5 as round 1. Stop rule: Small pair only if Tiny round 2 (plain mean of
# halves) beats Tiny round 1 plain mean (.111850) by >= 0.5%.
PY=/home/ec2-user/anaconda3/envs/pytorch/bin/python
cd /home/ec2-user/SageMaker/snap-or-retake/experiments/fast
export TORCHINDUCTOR_COMPILE_THREADS=2 OMP_NUM_THREADS=2
exec 9>/home/ec2-user/SageMaker/snap-or-retake/experiments/fast/gpu.lock
flock 9
test -f runs/xcnxs12_s42/fold3/val_private.csv || { echo "xcnxs12_s42 missing"; exit 1; }
T=xh12_s42+xcnxs12_s42
nice -n 10 $PY -u fast2.py --name x2h12a_s42 --channels-last --micro-batch 8 --seed 42 --lr 1e-4 --epochs 12 --pseudo $T --pseudo-weight .5 --pseudo-half 0 --note "cross-half pseudo round 2 (teacher xh12+xcnxs12 routed), half 0, Tiny long recipe; val contaminated, use xps_combine"
nice -n 10 $PY -u fast2.py --name x2h12b_s42 --channels-last --micro-batch 8 --seed 42 --lr 1e-4 --epochs 12 --pseudo $T --pseudo-weight .5 --pseudo-half 1 --note "cross-half pseudo round 2 (teacher xh12+xcnxs12 routed), half 1, Tiny long recipe; val contaminated, use xps_combine"
$PY xps_combine.py x2h12_s42 x2h12a_s42 x2h12b_s42 xh12_s42
$PY -c "
import sys; sys.argv=['x']
from tta_report import oof, rmse
import numpy as np
a=oof('x2h12a_s42/x2h12b_s42',''); v=rmse(a.pred,a.usability)
print('x2h12 plain mean', v); sys.exit(0 if v <= .111850*.995 else 1)" || { echo "stop rule: Small round 2 skipped"; exit 0; }
nice -n 10 $PY -u fast2.py --name x2cnxs12a_s42 --channels-last --arch convnext_small --micro-batch 4 --seed 42 --lr 1e-4 --epochs 12 --pseudo $T --pseudo-weight .5 --pseudo-half 0 --note "cross-half pseudo round 2, half 0, Small long recipe; val contaminated, use xps_combine"
nice -n 10 $PY -u fast2.py --name x2cnxs12b_s42 --channels-last --arch convnext_small --micro-batch 4 --seed 42 --lr 1e-4 --epochs 12 --pseudo $T --pseudo-weight .5 --pseudo-half 1 --note "cross-half pseudo round 2, half 1, Small long recipe; val contaminated, use xps_combine"
$PY xps_combine.py x2cnxs12_s42 x2cnxs12a_s42 x2cnxs12b_s42 xcnxs12_s42
