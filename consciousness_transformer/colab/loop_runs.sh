#!/bin/bash
# What the GPU machine runs now. Runs in one round share the GPU and one prepared set of puzzles.
cd "$(dirname "$0")/.."; export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROUND=r2; DATA=/content/puzzles_100k.pkl; O=/content/out/$ROUND; mkdir -p $O
[ -f $DATA ] || python -u scripts/train_loop.py --data $DATA --pool 100000 --helpers $(nproc) 2>/dev/null
run() { name=$1; shift; python -u scripts/train_loop.py --data $DATA --out $O/$name --batch 128 "$@" > $O/$name.log 2>$O/$name.err & }
run written_more --minutes 20 --lr 1e-3 --written-only --thoughts 4 --steps 6 --init /content/out/r1/written_only/best.pt
run base --minutes 20 --lr 1.5e-3
run one_step --minutes 10 --lr 1.5e-3 --one-step
wait
for f in $O/*.err; do grep -vi warn $f | tail -n 3; done
echo ALL DONE
