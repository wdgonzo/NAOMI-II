#!/bin/bash
# What the GPU machine runs now. Runs in one round share the GPU and one prepared set of puzzles.
cd "$(dirname "$0")/.."; export PYTHONPATH=.:src:scripts OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore
ROUND=r1; DATA=/content/puzzles_100k.pkl; O=/content/out/$ROUND; mkdir -p $O
[ -f $DATA ] || python -u scripts/train_loop.py --data $DATA --pool 100000 --helpers $(nproc) 2>/dev/null
run() { name=$1; shift; python -u scripts/train_loop.py --data $DATA --out $O/$name --batch 128 "$@" > $O/$name.log 2>$O/$name.err & }
run base --minutes 15 --lr 1.5e-3
run no_writes --minutes 15 --lr 1.5e-3 --no-writes
run written_only --minutes 15 --lr 1.5e-3 --written-only --thoughts 4 --steps 6
wait
for f in $O/*.err; do grep -vi warn $f | tail -n 3; done
echo ALL DONE
