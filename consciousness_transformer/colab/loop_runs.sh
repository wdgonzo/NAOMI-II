#!/bin/bash
# What the GPU machine runs now. Runs in one round share the GPU and one prepared set of puzzles.
cd "$(dirname "$0")/.."; export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROUND=r3; DATA=/content/puzzles_v2.pkl; O=/content/out/$ROUND; mkdir -p $O
[ -f $DATA ] || python -u scripts/train_loop.py --data $DATA --pool 110000 --helpers $(nproc) 2>/dev/null
run() { name=$1; shift; python -u scripts/train_loop.py --data $DATA --out $O/$name --batch 96 "$@" > $O/$name.log 2>$O/$name.err & }
run written --minutes 40 --lr 1.2e-3 --written-only --thoughts 4 --steps 8
run hidden --minutes 40 --lr 1.2e-3 --no-writes --steps 8
run one_step --minutes 25 --lr 1.2e-3 --one-step
wait
for f in $O/*.err; do grep -vi warn $f | tail -n 3; done
echo ALL DONE
