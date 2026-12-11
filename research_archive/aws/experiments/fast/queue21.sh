#!/bin/sh
PY=/home/ec2-user/anaconda3/envs/pytorch/bin/python
cd /home/ec2-user/SageMaker/snap-or-retake/experiments/fast
export TORCHINDUCTOR_COMPILE_THREADS=2 OMP_NUM_THREADS=2
exec 9>/home/ec2-user/SageMaker/snap-or-retake/experiments/fast/gpu.lock
flock 9
# predeclared stop rule: Small pair only if Tiny combined xh12_s42 beats h12_s42 (.115989) by >= 1%
$PY -c "import pandas as pd,sys; r=pd.read_csv('results.csv').set_index('name'); v=r.loc['xh12_s42','pooled_rmse']; print('xh12_s42',v); sys.exit(0 if v<=0.115989*0.99 else 1)" || { echo "stop rule: Small pair skipped"; exit 0; }
T=h12_s42+cnxs12_s42
nice -n 10 $PY -u fast2.py --name xcnxs12a_s42 --channels-last --arch convnext_small --micro-batch 4 --seed 42 --lr 1e-4 --epochs 12 --pseudo $T --pseudo-weight .5 --pseudo-half 0 --note "cross-half pseudo, half 0, Small long recipe; val score contaminated, use xps_combine"
nice -n 10 $PY -u fast2.py --name xcnxs12b_s42 --channels-last --arch convnext_small --micro-batch 4 --seed 42 --lr 1e-4 --epochs 12 --pseudo $T --pseudo-weight .5 --pseudo-half 1 --note "cross-half pseudo, half 1, Small long recipe; val score contaminated, use xps_combine"
$PY xps_combine.py xcnxs12_s42 xcnxs12a_s42 xcnxs12b_s42 cnxs12_s42
